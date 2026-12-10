// Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).

#include "rocksdb/block_sampler.h"

#include <string>
#include <unordered_map>
#include <vector>

#include "db/column_family.h"
#include "db/db_impl/db_impl.h"
#include "db/dbformat.h"
#include "db/memtable.h"
#include "db/memtable_list.h"
#include "db/range_del_aggregator.h"
#include "db/table_cache.h"
#include "db/version_set.h"
#include "table/merging_iterator.h"
#include "table/scoped_arena_iterator.h"
#include "table/table_reader.h"
#include "util/cast_util.h"
#include "util/hash.h"

namespace ROCKSDB_NAMESPACE {

namespace {

using ProbeFn = std::function<bool(const Slice&, const Slice&, bool)>;

uint64_t Mix(uint64_t seed, uint64_t x) {
  return Hash64(reinterpret_cast<const char*>(&x), sizeof(x), seed);
}

// Block `index` of a file is selected if it is at the random position, drawn
// from the file seed, of its run of `spacing` consecutive blocks.
bool Selected(uint64_t spacing, uint64_t file_seed, uint64_t index) {
  return index % spacing == Mix(file_seed, index / spacing) % spacing;
}

// Drops the entries that a reader at the snapshot cannot see: an entry newer
// than the snapshot, and an entry that a newer entry of the same user key
// hides. The entries must come in internal key order.
class VisibilityFilter {
 public:
  VisibilityFilter(const Comparator* ucmp, SequenceNumber snap_seq)
      : ucmp_(ucmp), snap_seq_(snap_seq) {}

  bool Visible(const ParsedInternalKey& parsed) {
    if (parsed.sequence > snap_seq_) {
      return false;
    }
    if (has_last_ && ucmp_->Equal(parsed.user_key, last_user_key_)) {
      return false;
    }
    last_user_key_.assign(parsed.user_key.data(), parsed.user_key.size());
    has_last_ = true;
    return true;
  }

 private:
  const Comparator* ucmp_;
  SequenceNumber snap_seq_;
  std::string last_user_key_;
  bool has_last_ = false;
};

class BlockSamplerImpl : public BlockSampler {
 public:
  BlockSamplerImpl(DBImpl* db, ColumnFamilyData* cfd, SequenceNumber snap_seq)
      : db_(db),
        cfd_(cfd),
        // The sampler can live across calls and be destroyed on another
        // thread, so it holds its own reference instead of the thread-local
        // SuperVersion, which must go back to the same thread before its next
        // read.
        sv_(cfd->GetReferencedSuperVersion(db)),
        ucmp_(cfd->user_comparator()),
        prefix_extractor_(sv_->mutable_cf_options.prefix_extractor.get()),
        snap_seq_(snap_seq) {
    // Sampled blocks are random, so a later read is unlikely to reuse them.
    // Probes read the filters and blocks of the same rows again, so they
    // fill the cache.
    data_ro_.fill_cache = false;
    // A Seek of a table iterator then checks the prefix filter first.
    probe_ro_.total_order_seek = false;
  }

  ~BlockSamplerImpl() override {
    // The iterators read the memtables and the table readers, so they go
    // before the table cache handles and the SuperVersion.
    file_iters_.clear();
    mem_iter_.set(nullptr);
    for (auto* handle : handles_) {
      cfd_->table_cache()->get_cache().Release(handle);
    }
    db_->CleanupSuperVersion(sv_);
  }

  Status Sample(const Slice& lower, const Slice& upper, uint64_t spacing,
                uint64_t seed, BlockSampleSink* sink) override {
    if (spacing == 0) {
      return Status::InvalidArgument("block sampling needs a positive spacing");
    }
    auto in_range = [&](const Slice& user_key) {
      return ucmp_->Compare(user_key, lower) >= 0 &&
             ucmp_->Compare(user_key, upper) < 0;
    };

    // All the checks come before the first call to the sink.
    ReadRangeDelAggregator range_dels(&cfd_->internal_comparator(), snap_seq_);
    range_dels.AddTombstones(std::unique_ptr<FragmentedRangeTombstoneIterator>(
        sv_->mem->NewRangeTombstoneIterator(ReadOptions(), snap_seq_,
                                            false /* immutable_memtable */)));
    Status s = sv_->imm->AddRangeTombstoneIterators(
        ReadOptions(), nullptr /* arena */, &range_dels);
    if (!s.ok()) {
      return s;
    }
    if (!range_dels.IsEmpty()) {
      return Status::NotSupported("the memtables hold range deletions");
    }

    struct FileToSample {
      int level;
      const FileMetaData* file;
      TableReader* table;
      // The largest user key of the previous file of a sorted level.
      Slice left;
    };
    std::vector<FileToSample> files;
    auto* storage_info = sv_->current->storage_info();
    for (int level = 0; level < storage_info->num_levels(); level++) {
      const FileMetaData* prev = nullptr;
      for (const auto* file : storage_info->LevelFiles(level)) {
        // In a sorted level, the entries of the last user keys of the
        // previous file can continue in this file.
        const FileMetaData* left = level > 0 ? prev : nullptr;
        prev = file;
        if (ucmp_->Compare(file->largest.user_key(), lower) < 0 ||
            ucmp_->Compare(file->smallest.user_key(), upper) >= 0) {
          continue;
        }
        TableReader* table = nullptr;
        s = GetTable(file, &table);
        if (!s.ok()) {
          return s;
        }
        // `FileMetaData::num_range_deletions` is not set for every file, so
        // the table properties decide.
        auto props = table->GetTableProperties();
        if (props == nullptr || props->num_range_deletions > 0) {
          return Status::NotSupported("an SST file holds range deletions");
        }
        Slice left_key = left != nullptr ? left->largest.user_key() : Slice();
        files.push_back(FileToSample{level, file, table, left_key});
      }
    }

    {
      // Merged, the memtables give the entries of a key newest first, as an
      // SST block does.
      Arena arena;
      ScopedArenaIterator it(NewMemtableIterator(&arena));
      InternalKey seek_key(lower, kMaxSequenceNumber, kValueTypeForSeek);
      VisibilityFilter filter(ucmp_, snap_seq_);
      sink->BeginBlock(-1, 0, Slice());
      for (it->Seek(seek_key.Encode()); it->Valid(); it->Next()) {
        ParsedInternalKey parsed;
        s = ParseInternalKey(it->key(), &parsed, false /* log_err_key */);
        if (!s.ok() || ucmp_->Compare(parsed.user_key, upper) >= 0) {
          break;
        }
        if (filter.Visible(parsed)) {
          sink->Entry(parsed.user_key, it->value(), parsed.type == kTypeValue);
        }
      }
      sink->EndBlock();
      if (s.ok()) {
        s = it->status();
      }
      if (!s.ok()) {
        return s;
      }
    }

    for (const auto& f : files) {
      const uint64_t file_number = f.file->fd.GetNumber();
      const uint64_t file_seed = Mix(seed, file_number);
      std::vector<TableReader::IndexEntryInfo> entries;
      s = f.table->ListIndexEntries(index_ro_, entries);
      if (!s.ok()) {
        return s;
      }
      // Block j holds the user keys from entries[j - 1].user_key to
      // entries[j].user_key. The lower end is in block j only if a user key
      // spans blocks j - 1 and j.
      size_t first = 0;
      while (first < entries.size() &&
             ucmp_->Compare(entries[first].user_key, lower) < 0) {
        first++;
      }
      size_t last = first;
      while (last < entries.size() &&
             (last == 0 ||
              ucmp_->Compare(entries[last - 1].user_key, upper) < 0)) {
        last++;
      }
      for (size_t j = first; j < last; j++) {
        if (!Selected(spacing, file_seed, j - first)) {
          continue;
        }
        Slice prev = j > 0 ? Slice(entries[j - 1].user_key) : f.left;
        VisibilityFilter filter(ucmp_, snap_seq_);
        Status parse_status;
        sink->BeginBlock(f.level, file_number, prev);
        s = f.table->ScanDataBlock(
            data_ro_, entries[j].offset, entries[j].size,
            [&](const Slice& ikey, const Slice& value) {
              ParsedInternalKey parsed;
              Status ps =
                  ParseInternalKey(ikey, &parsed, false /* log_err_key */);
              if (!ps.ok()) {
                if (parse_status.ok()) {
                  parse_status = ps;
                }
                return;
              }
              if (in_range(parsed.user_key) && filter.Visible(parsed)) {
                sink->Entry(parsed.user_key, value, parsed.type == kTypeValue);
              }
            });
        sink->EndBlock();
        if (s.ok()) {
          s = parse_status;
        }
        if (!s.ok()) {
          return s;
        }
      }
    }
    return Status::OK();
  }

  Status Probe(ProbeScope scope, int level, uint64_t file_number,
               const Slice& seek_user_key, const Slice& prefix,
               const ProbeFn& fn) override {
    auto* storage_info = sv_->current->storage_info();
    if (level >= storage_info->num_levels()) {
      return Status::InvalidArgument("no such level");
    }
    const auto& l0_files = storage_info->LevelFiles(0);
    size_t l0_index = 0;
    if (level == 0) {
      while (l0_index < l0_files.size() &&
             l0_files[l0_index]->fd.GetNumber() != file_number) {
        l0_index++;
      }
      if (l0_index == l0_files.size()) {
        return Status::InvalidArgument("no such L0 file");
      }
    }
    InternalKey ikey(seek_user_key, snap_seq_, kValueTypeForSeek);
    bool stopped = false;

    if (scope == kSameRun) {
      if (level < 0) {
        return ProbeMemtables(ikey.Encode(), prefix, fn);
      }
      if (level == 0) {
        return ProbeFile(l0_files[l0_index], ikey.Encode(), seek_user_key,
                         prefix, fn, &stopped);
      }
      return ProbeLevel(level, ikey.Encode(), seek_user_key, prefix, fn);
    }

    if (level < 0) {
      // The memtables are the newest run.
      return Status::OK();
    }
    Status s = ProbeMemtables(ikey.Encode(), prefix, fn);
    // L0 files are ordered newest first.
    const size_t newer_l0_files = level == 0 ? l0_index : l0_files.size();
    for (size_t i = 0; s.ok() && i < newer_l0_files; i++) {
      s = ProbeFile(l0_files[i], ikey.Encode(), seek_user_key, prefix, fn,
                    &stopped);
    }
    for (int l = 1; s.ok() && l < level; l++) {
      s = ProbeLevel(l, ikey.Encode(), seek_user_key, prefix, fn);
    }
    return s;
  }

 private:
  InternalIterator* NewMemtableIterator(Arena* arena) {
    ReadOptions ro;
    ro.total_order_seek = true;
    std::vector<InternalIterator*> iters;
    iters.push_back(sv_->mem->NewIterator(ro, arena));
    sv_->imm->AddIterators(ro, &iters, arena);
    return NewMergingIterator(&cfd_->internal_comparator(), iters.data(),
                              static_cast<int>(iters.size()), arena);
  }

  // The table reader of `file`, held until the sampler is destroyed.
  Status GetTable(const FileMetaData* file, TableReader** table) {
    *table = file->fd.table_reader;
    if (*table != nullptr) {
      return Status::OK();
    }
    TableCache::TypedHandle* handle = nullptr;
    Status s = cfd_->table_cache()->FindTable(
        index_ro_, *cfd_->soptions(), cfd_->internal_comparator(), *file,
        &handle, sv_->mutable_cf_options.block_protection_bytes_per_key,
        sv_->mutable_cf_options.prefix_extractor);
    if (!s.ok()) {
      return s;
    }
    handles_.push_back(handle);
    *table = cfd_->table_cache()->get_cache().Value(handle);
    return Status::OK();
  }

  Status ProbeMemtables(const Slice& ikey, const Slice& prefix,
                        const ProbeFn& fn) {
    if (mem_iter_.get() == nullptr) {
      mem_iter_.set(NewMemtableIterator(&arena_));
    }
    mem_iter_->Seek(ikey);
    bool stopped = false;
    return VisitPrefix(mem_iter_.get(), prefix, fn, &stopped);
  }

  // Probes the files of a sorted level from the file that can hold `ikey`.
  // The entries with `prefix` can continue into the next files.
  Status ProbeLevel(int level, const Slice& ikey, const Slice& user_key,
                    const Slice& prefix, const ProbeFn& fn) {
    auto* storage_info = sv_->current->storage_info();
    const auto& files = storage_info->LevelFiles(level);
    size_t i = static_cast<size_t>(FindFile(
        cfd_->internal_comparator(), storage_info->LevelFilesBrief(level),
        ikey));
    for (; i < files.size(); i++) {
      bool stopped = false;
      Status s = ProbeFile(files[i], ikey, user_key, prefix, fn, &stopped);
      if (!s.ok() || stopped || i + 1 == files.size() ||
          !files[i + 1]->smallest.user_key().starts_with(prefix)) {
        return s;
      }
    }
    return Status::OK();
  }

  // Probes one file. The file is skipped without a read if its key range or
  // its prefix filter rules out the entries.
  Status ProbeFile(const FileMetaData* file, const Slice& ikey,
                   const Slice& user_key, const Slice& prefix,
                   const ProbeFn& fn, bool* stopped) {
    if (ucmp_->Compare(file->largest.user_key(), user_key) < 0) {
      return Status::OK();
    }
    // `user_key` starts with `prefix`, so a file that starts after it with
    // another prefix holds no entry with `prefix`.
    const Slice smallest = file->smallest.user_key();
    if (ucmp_->Compare(smallest, user_key) > 0 &&
        !smallest.starts_with(prefix)) {
      return Status::OK();
    }
    auto& iter = file_iters_[file->fd.GetNumber()];
    if (iter == nullptr) {
      TableReader* table = nullptr;
      Status s = GetTable(file, &table);
      if (!s.ok()) {
        return s;
      }
      iter.reset(table->NewIterator(probe_ro_, prefix_extractor_,
                                    nullptr /* arena */,
                                    false /* skip_filters */,
                                    TableReaderCaller::kUserIterator));
    }
    iter->Seek(ikey);
    return VisitPrefix(iter.get(), prefix, fn, stopped);
  }

  // Passes to `fn` the visible entries of `it`, from its position, while
  // their user key starts with `prefix`. Sets `stopped` if `fn` stops.
  Status VisitPrefix(InternalIterator* it, const Slice& prefix,
                     const ProbeFn& fn, bool* stopped) {
    VisibilityFilter filter(ucmp_, snap_seq_);
    for (; it->Valid(); it->Next()) {
      ParsedInternalKey parsed;
      Status s = ParseInternalKey(it->key(), &parsed, false /* log_err_key */);
      if (!s.ok()) {
        return s;
      }
      if (!parsed.user_key.starts_with(prefix)) {
        return Status::OK();
      }
      if (filter.Visible(parsed) &&
          !fn(parsed.user_key, it->value(), parsed.type == kTypeValue)) {
        *stopped = true;
        return Status::OK();
      }
    }
    return it->status();
  }

  DBImpl* db_;
  ColumnFamilyData* cfd_;
  SuperVersion* sv_;
  const Comparator* ucmp_;
  const SliceTransform* prefix_extractor_;
  SequenceNumber snap_seq_;
  ReadOptions data_ro_;
  ReadOptions index_ro_;
  ReadOptions probe_ro_;
  Arena arena_;
  ScopedArenaIterator mem_iter_;
  std::unordered_map<uint64_t, std::unique_ptr<InternalIterator>> file_iters_;
  std::vector<TableCache::TypedHandle*> handles_;
};

}  // namespace

Status BlockSampler::Open(DB* db, ColumnFamilyHandle* column_family,
                          const Snapshot* snapshot,
                          std::unique_ptr<BlockSampler>* sampler) {
  if (db == nullptr || column_family == nullptr || snapshot == nullptr) {
    return Status::InvalidArgument(
        "block sampling needs a DB, a column family and a snapshot");
  }
  sampler->reset(new BlockSamplerImpl(
      static_cast_with_check<DBImpl>(db->GetRootDB()),
      static_cast_with_check<ColumnFamilyHandleImpl>(column_family)->cfd(),
      snapshot->GetSequenceNumber()));
  return Status::OK();
}

}  // namespace ROCKSDB_NAMESPACE
