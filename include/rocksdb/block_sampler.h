// Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).

#pragma once

#include <cstdint>
#include <functional>
#include <memory>

#include "rocksdb/db.h"
#include "rocksdb/slice.h"
#include "rocksdb/status.h"

namespace ROCKSDB_NAMESPACE {

// Receives the entries of the sampled blocks, one block at a time. The sink
// gets only the entries that a reader at the snapshot of the sampler can see
// in the block: an entry newer than the snapshot, or an entry that a newer
// entry of the same user key in the block hides, is dropped.
class BlockSampleSink {
 public:
  virtual ~BlockSampleSink() {}

  // Starts a block of file `file_number` on `level`. `prev_index_key` is the
  // user key of the index entry of the previous block in the file, which is
  // not less than the last user key of that block. For the first block of a
  // file on level 1 or higher, it is the largest user key of the previous
  // file of the level; for the first block of an L0 file, or of the first
  // file of a level, it is empty. The memtables come first, as one block of
  // level -1 that holds all their entries in the range in internal key order.
  virtual void BeginBlock(int level, uint64_t file_number,
                          const Slice& prev_index_key) = 0;

  // `is_put` is true for a value and false for any other type of entry, for
  // example a deletion.
  virtual void Entry(const Slice& user_key, const Slice& value,
                     bool is_put) = 0;

  virtual void EndBlock() = 0;
};

// Samples the data blocks of a column family at a snapshot. The sampler pins
// the memtables and the SST files of the column family when it opens, so
// Sample and Probe see the same sorted runs.
class BlockSampler {
 public:
  enum ProbeScope {
    // The sorted run that holds the file: the memtables for level -1, the
    // file itself on level 0, or the whole level on a higher level.
    kSameRun,
    // The sorted runs that are newer than the run that holds the file.
    kNewerRuns,
  };

  virtual ~BlockSampler() {}

  // `snapshot` must not be null, and it must stay alive while the sampler is
  // in use.
  static Status Open(DB* db, ColumnFamilyHandle* column_family,
                     const Snapshot* snapshot,
                     std::unique_ptr<BlockSampler>* sampler);

  // Passes the entries with a user key in [lower, upper) of a random subset
  // of the data blocks to `sink`. In each SST file, the sampler selects one
  // random block in each run of `spacing` consecutive blocks, so each block
  // is selected with probability 1 / spacing, whatever its level. The
  // memtables are passed whole, and the sink samples their entries itself.
  // The sampled blocks do not fill the block cache.
  //
  // Returns InvalidArgument if `spacing` is 0. Returns NotSupported, before
  // the first call to `sink`, if the memtables or an SST file in the range
  // hold range deletions, because the sample does not apply them. Returns
  // NotSupported also if the table of a file cannot list its data blocks;
  // `sink` can then have received entries.
  virtual Status Sample(const Slice& lower, const Slice& upper,
                        uint64_t spacing, uint64_t seed,
                        BlockSampleSink* sink) = 0;

  // Passes to `fn` the entries of the sorted runs in `scope` whose user key
  // starts with `prefix` and is not less than `seek_user_key`, which must
  // start with `prefix`. As in Sample, only the entries that a reader at the
  // snapshot can see are passed. The runs are visited newest first, and the
  // entries of a run in key order; `fn` returns false to stop the current
  // run. In a sorted level, the probe continues into the next file while its
  // first key starts with `prefix`. A file whose prefix filter rules out
  // `seek_user_key` is skipped without a read of its data blocks.
  virtual Status Probe(
      ProbeScope scope, int level, uint64_t file_number,
      const Slice& seek_user_key, const Slice& prefix,
      const std::function<bool(const Slice& user_key, const Slice& value,
                               bool is_put)>& fn) = 0;
};

}  // namespace ROCKSDB_NAMESPACE
