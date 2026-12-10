// Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).

#include "rocksdb/block_sampler.h"

#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "db/db_test_util.h"
#include "port/stack_trace.h"
#include "rocksdb/filter_policy.h"
#include "rocksdb/slice_transform.h"
#include "rocksdb/sst_file_writer.h"
#include "rocksdb/table.h"
#include "test_util/testharness.h"

namespace ROCKSDB_NAMESPACE {

namespace {

struct SampledEntry {
  std::string user_key;
  std::string value;
  bool is_put;
};

struct SampledBlock {
  int level;
  uint64_t file_number;
  std::string prev_index_key;
  std::vector<SampledEntry> entries;
};

class RecordingSink : public BlockSampleSink {
 public:
  void BeginBlock(int level, uint64_t file_number,
                  const Slice& prev_index_key) override {
    blocks.push_back(
        SampledBlock{level, file_number, prev_index_key.ToString(), {}});
  }

  void Entry(const Slice& user_key, const Slice& value, bool is_put) override {
    blocks.back().entries.push_back(
        SampledEntry{user_key.ToString(), value.ToString(), is_put});
  }

  void EndBlock() override {}

  std::vector<SampledBlock> blocks;
};

// All keys have the same length, so that no key is a prefix of another.
constexpr size_t kKeyLen = 6;

std::string KeyOf(int i) {
  char buf[16];
  snprintf(buf, sizeof(buf), "k%05d", i);
  return buf;
}

// A versioned key: `row` followed by the inverted `ts` in big-endian order,
// so the versions of a row sort newest first.
std::string RowKey(const std::string& row, uint64_t ts) {
  std::string key = row;
  const uint64_t inverted = ~ts;
  for (int shift = 56; shift >= 0; shift -= 8) {
    key.push_back(static_cast<char>((inverted >> shift) & 0xff));
  }
  return key;
}

}  // namespace

class BlockSamplerTest : public DBTestBase {
 public:
  BlockSamplerTest()
      : DBTestBase("block_sampler_test", /*env_do_fsync=*/false) {}

 protected:
  std::string WriteSst(
      const Options& options, const std::string& name,
      const std::vector<std::pair<std::string, std::string>>& kvs) {
    const std::string dir = dbname_ + "_sst_files";
    EXPECT_OK(env_->CreateDirIfMissing(dir));
    const std::string path = dir + "/" + name + ".sst";
    SstFileWriter writer(EnvOptions(), options);
    EXPECT_OK(writer.Open(path));
    for (const auto& kv : kvs) {
      EXPECT_OK(writer.Put(kv.first, kv.second));
    }
    EXPECT_OK(writer.Finish());
    return path;
  }

  // Checks that the sample at spacing 1, without the entries that a newer
  // sorted run hides, is what a read at `snapshot` returns.
  void CheckSampleAtSnapshot(const Snapshot* snapshot) {
    std::unique_ptr<BlockSampler> sampler;
    ASSERT_OK(BlockSampler::Open(db_, db_->DefaultColumnFamily(), snapshot,
                                 &sampler));
    RecordingSink sink;
    ASSERT_OK(sampler->Sample("k", "l", 1, 42, &sink));

    // A user key can span two blocks of a run, so a run can pass an older
    // entry of a key in a later block.
    std::map<std::pair<int, uint64_t>, std::set<std::string>> seen_in_run;
    std::map<std::string, SampledEntry> newest;
    for (const auto& block : sink.blocks) {
      const auto run = std::make_pair(
          block.level, block.level > 0 ? uint64_t{0} : block.file_number);
      for (const auto& entry : block.entries) {
        if (!seen_in_run[run].insert(entry.user_key).second) {
          continue;
        }
        bool hidden = false;
        ASSERT_OK(sampler->Probe(
            BlockSampler::kNewerRuns, block.level, block.file_number,
            entry.user_key, entry.user_key,
            [&](const Slice& /*user_key*/, const Slice& /*value*/,
                bool /*is_put*/) {
              hidden = true;
              return false;
            }));
        if (!hidden) {
          ASSERT_TRUE(newest.emplace(entry.user_key, entry).second)
              << "two runs hold the newest entry of " << entry.user_key;
        }
      }
    }
    std::map<std::string, std::string> sampled;
    for (const auto& kv : newest) {
      if (kv.second.is_put) {
        sampled[kv.first] = kv.second.value;
      }
    }

    ReadOptions ro;
    ro.snapshot = snapshot;
    ro.total_order_seek = true;
    std::map<std::string, std::string> read;
    std::unique_ptr<Iterator> it(db_->NewIterator(ro));
    for (it->SeekToFirst(); it->Valid(); it->Next()) {
      read[it->key().ToString()] = it->value().ToString();
    }
    ASSERT_OK(it->status());
    ASSERT_EQ(sampled, read);
  }
};

TEST_F(BlockSamplerTest, SelectsOneBlockInEachRunOfBlocks) {
  Options options = CurrentOptions();
  options.compression = kNoCompression;
  options.disable_auto_compactions = true;
  BlockBasedTableOptions table_options;
  table_options.block_size = 1024;
  options.table_factory.reset(NewBlockBasedTableFactory(table_options));
  DestroyAndReopen(options);
  for (int i = 0; i < 1000; i++) {
    ASSERT_OK(Put(KeyOf(i), std::string(100, 'v')));
  }
  ASSERT_OK(Flush());
  ASSERT_EQ(NumTableFilesAtLevel(0), 1);

  const Snapshot* snapshot = db_->GetSnapshot();
  std::unique_ptr<BlockSampler> sampler;
  ASSERT_OK(BlockSampler::Open(db_, db_->DefaultColumnFamily(), snapshot,
                               &sampler));

  // At spacing 1 the sample holds every block, and the first key of a block
  // identifies it.
  RecordingSink all;
  ASSERT_OK(sampler->Sample("k", "l", 1, 0, &all));
  std::map<std::string, size_t> block_of;
  for (const auto& block : all.blocks) {
    if (block.level >= 0) {
      ASSERT_FALSE(block.entries.empty());
      block_of.emplace(block.entries.front().user_key, block_of.size());
    }
  }
  const size_t num_blocks = block_of.size();
  ASSERT_GT(num_blocks, size_t{40});

  const uint64_t kSpacing = 4;
  const int kSeeds = 400;
  std::vector<int> times_selected(num_blocks);
  for (int seed = 0; seed < kSeeds; seed++) {
    RecordingSink sink;
    ASSERT_OK(sampler->Sample("k", "l", kSpacing, seed, &sink));
    std::vector<int> selected_in_run((num_blocks + kSpacing - 1) / kSpacing);
    for (const auto& block : sink.blocks) {
      if (block.level < 0) {
        continue;
      }
      ASSERT_FALSE(block.entries.empty());
      auto it = block_of.find(block.entries.front().user_key);
      ASSERT_NE(it, block_of.end());
      times_selected[it->second]++;
      selected_in_run[it->second / kSpacing]++;
    }
    for (size_t run = 0; run < selected_in_run.size(); run++) {
      if ((run + 1) * kSpacing <= num_blocks) {
        ASSERT_EQ(selected_in_run[run], 1) << "seed " << seed;
      } else {
        ASSERT_LE(selected_in_run[run], 1) << "seed " << seed;
      }
    }
  }
  // A block is selected 100 times in 400 on average, with a standard
  // deviation of about 9.
  for (size_t j = 0; j < num_blocks; j++) {
    EXPECT_GT(times_selected[j], 50) << "block " << j;
    EXPECT_LT(times_selected[j], 150) << "block " << j;
  }
  db_->ReleaseSnapshot(snapshot);
}

TEST_F(BlockSamplerTest, SampleAndProbesSeeTheSnapshot) {
  Options options = CurrentOptions();
  options.compression = kNoCompression;
  options.disable_auto_compactions = true;
  options.prefix_extractor.reset(NewFixedPrefixTransform(kKeyLen));
  BlockBasedTableOptions table_options;
  table_options.block_size = 256;
  table_options.filter_policy.reset(NewBloomFilterPolicy(10));
  table_options.whole_key_filtering = false;
  options.table_factory.reset(NewBlockBasedTableFactory(table_options));
  DestroyAndReopen(options);

  for (int i = 0; i < 300; i++) {
    ASSERT_OK(Put(KeyOf(i), "a" + std::to_string(i)));
  }
  ASSERT_OK(Flush());
  ASSERT_OK(db_->CompactRange(CompactRangeOptions(), nullptr, nullptr));
  for (int i = 0; i < 300; i += 3) {
    ASSERT_OK(Put(KeyOf(i), "b" + std::to_string(i)));
  }
  ASSERT_OK(Flush());
  for (int i = 0; i < 300; i += 4) {
    ASSERT_OK(Delete(KeyOf(i)));
  }
  ASSERT_OK(Flush());
  for (int i = 0; i < 300; i += 5) {
    ASSERT_OK(Put(KeyOf(i), "c" + std::to_string(i)));
  }
  const Snapshot* first = db_->GetSnapshot();
  // These writes are newer than `first`. The flush writes them to an L0
  // file together with the older entries of the same keys.
  for (int i = 0; i < 300; i += 7) {
    ASSERT_OK(Put(KeyOf(i), "d" + std::to_string(i)));
  }
  for (int i = 1; i < 300; i += 6) {
    ASSERT_OK(Delete(KeyOf(i)));
  }
  ASSERT_OK(Flush());
  for (int i = 2; i < 300; i += 9) {
    ASSERT_OK(Put(KeyOf(i), "e" + std::to_string(i)));
  }
  const Snapshot* second = db_->GetSnapshot();
  for (int i = 0; i < 300; i += 11) {
    ASSERT_OK(Put(KeyOf(i), "f" + std::to_string(i)));
  }

  CheckSampleAtSnapshot(first);
  CheckSampleAtSnapshot(second);
  db_->ReleaseSnapshot(first);
  db_->ReleaseSnapshot(second);
}

// The versions of one row can be in two files of a level. A probe of the run
// of the first file continues into the second file, and so does a probe of
// the newer runs from an older level.
TEST_F(BlockSamplerTest, ProbesFollowARowIntoTheNextFileOfALevel) {
  Options options = CurrentOptions();
  options.disable_auto_compactions = true;
  // The ingested files below then go to the lowest level that they fit.
  options.level_compaction_dynamic_level_bytes = false;
  options.prefix_extractor.reset(NewFixedPrefixTransform(4));
  BlockBasedTableOptions table_options;
  table_options.filter_policy.reset(NewBloomFilterPolicy(10));
  table_options.whole_key_filtering = false;
  options.table_factory.reset(NewBlockBasedTableFactory(table_options));
  DestroyAndReopen(options);
  const int bottom = options.num_levels - 1;

  // Z goes to the bottom level. X and Y overlap Z, so they go to the level
  // above it, where X ends and Y starts inside row "r000".
  ASSERT_OK(db_->IngestExternalFile(
      {WriteSst(options, "z",
                {{RowKey("q000", 0), "z"}, {RowKey("r000", 5), "z"}})},
      IngestExternalFileOptions()));
  ASSERT_OK(db_->IngestExternalFile(
      {WriteSst(options, "x",
                {{RowKey("q000", 1), "x"},
                 {RowKey("r000", 9), "x"},
                 {RowKey("r000", 8), "x"}}),
       WriteSst(options, "y",
                {{RowKey("r000", 7), "y"}, {RowKey("s000", 1), "y"}})},
      IngestExternalFileOptions()));

  ColumnFamilyMetaData meta;
  db_->GetColumnFamilyMetaData(&meta);
  ASSERT_EQ(meta.levels[bottom].files.size(), size_t{1});
  ASSERT_EQ(meta.levels[bottom - 1].files.size(), size_t{2});
  const auto& upper_files = meta.levels[bottom - 1].files;
  ASSERT_EQ(upper_files[0].largestkey, RowKey("r000", 8));
  ASSERT_EQ(upper_files[1].smallestkey, RowKey("r000", 7));
  const uint64_t x = upper_files[0].file_number;
  const uint64_t y = upper_files[1].file_number;
  const uint64_t z = meta.levels[bottom].files[0].file_number;

  const Snapshot* snapshot = db_->GetSnapshot();
  std::unique_ptr<BlockSampler> sampler;
  ASSERT_OK(BlockSampler::Open(db_, db_->DefaultColumnFamily(), snapshot,
                               &sampler));
  std::vector<std::string> visited;
  auto visit = [&](const Slice& user_key, const Slice& /*value*/,
                   bool /*is_put*/) {
    visited.push_back(user_key.ToString());
    return true;
  };
  const std::vector<std::string> expected = {RowKey("r000", 8),
                                             RowKey("r000", 7)};

  ASSERT_OK(sampler->Probe(BlockSampler::kSameRun, bottom - 1, x,
                           RowKey("r000", 8), "r000", visit));
  ASSERT_EQ(visited, expected);

  visited.clear();
  ASSERT_OK(sampler->Probe(BlockSampler::kNewerRuns, bottom, z,
                           RowKey("r000", 8), "r000", visit));
  ASSERT_EQ(visited, expected);

  // The first block of Y gets the last key of X as its previous index key.
  RecordingSink sink;
  ASSERT_OK(sampler->Sample("q", "t", 1, 0, &sink));
  bool found_y = false;
  for (const auto& block : sink.blocks) {
    if (block.level == bottom - 1 && block.file_number == y) {
      ASSERT_EQ(block.prev_index_key, RowKey("r000", 8));
      found_y = true;
      break;
    }
  }
  ASSERT_TRUE(found_y);
  db_->ReleaseSnapshot(snapshot);
}

}  // namespace ROCKSDB_NAMESPACE

int main(int argc, char** argv) {
  ROCKSDB_NAMESPACE::port::InstallStackTraceHandler();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
