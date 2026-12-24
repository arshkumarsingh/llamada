"""tinystories_ref.py - the data side of llama2.c's training, lifted from
ref/llama2.c/tinystories.py, for llamada to read. The lifted lines are
llama2.c's, under its MIT license (see LICENSE-llama2.c).

    python -I tools/tinystories_ref.py stories <shard.json> <stories> [which]

writes the stories of one TinyStories shard as tinystories.py's
process_shard reads them (lines 132-136: json.load, example["story"],
.strip()): each in UTF-8, ended by a NUL byte, for `llamada_train
pretokenize` (and `ref_dump pretokenize`) to encode. `which`, if given,
picks stories by their number from 0, in the shard's order: "0-299,355"
is the first 300 and story 355. tinystories.py encodes them with
sentencepiece; llamada encodes them with run.c's encode() instead (the
user's choice: README, Training data).

    python -I tools/tinystories_ref.py windows <shard.bin> <count> <windows.txt>

writes where the first `count` windows that train.py's validation batches
read start in a pretokenized shard (uint16 token ids): PretokDataset's
__iter__ (lines 185-223) for split "val", as train.py runs it (no
DataLoader workers, no DDP: rng seed 42). Batch k of train.py's
estimate_loss holds windows k * batch_size .. (k + 1) * batch_size - 1.
Each window is max_seq_len + 1 ids: x is all but the last, y all but the
first. The file is "max_seq_len <n>", then one start a line.

    python -I tools/tinystories_ref.py train-windows <shard.bin> <count> <windows.txt>

the same for the first `count` windows train.py's training batches read
(split "train", which train.py iterates once, from its first batch):
PretokDataset shuffles the 49 training shards' names (data01.bin ..
data49.bin, as sorted (glob) lists them once tinystories.py has
pretokenized all 50), with the same rng as above, and reads data26.bin
first. <shard.bin> stands for that shard (the user unpacks only the
shards in use); counts past its windows are refused, as they would need
the next shard (data24.bin).

    python -I tools/tinystories_ref.py train-windows <folder> <count> <windows.txt>

the same across the shards pretokenized in <folder>, data26.bin first,
then data24.bin, ..., and over the 49 again in PretokDataset's next
order once all are read. Each shard's length decides how many draws its
shuffle takes, so every shard the windows reach, and every one before
it, must be there; a count that would read on into one that isn't is
refused, naming it. Before each shard's starts the file says
"shard <name>" (llamada_train then takes the folder for the shard).

The standard library only, so it runs with python -I.
"""
import json
import os
import random
import sys

MAX_SEQ_LEN = 256  # train.py's max_seq_len


def picked(which, n):
    """The story numbers "0-299,355" names, each below n, in the shard's order."""
    ks = set()
    for part in which.split(","):
        a, _, b = part.partition("-")
        ks.update(range(int(a), int(b or a) + 1))
    if max(ks) >= n:
        sys.exit(f"the shard has {n} stories, not {max(ks) + 1}")
    return sorted(ks)


def stories(shard, out, which=None):
    # process_shard, lines 131-136; open() as on Linux, where it reads UTF-8
    with open(shard, "r", encoding="utf-8") as f:
        data = json.load(f)
    ks = range(len(data)) if which is None else picked(which, len(data))
    n = 0
    with open(out, "wb") as o:
        for k in ks:
            example = data[k]
            text = example["story"]
            text = text.strip()  # get rid of leading/trailing whitespace
            try:
                b = text.encode("utf-8")
            except UnicodeEncodeError as e:
                sys.exit(f"{shard}: story {k} is not valid Unicode: {e}")
            if b"\0" in b:
                sys.exit(f"{shard}: story {k} holds a NUL, where C's encode() would stop")
            o.write(b + b"\0")
            n += 1
    print(f"{n} stories of {len(data)}", file=sys.stderr)


def windows(shard_path, count, out):
    # PretokDataset.__iter__, lines 185-223, split "val"; only the plumbing
    # changes: the shard's length from its size rather than np.memmap, and
    # starts kept rather than windows yielded
    max_seq_len = MAX_SEQ_LEN
    worker_id = 0  # train.py: num_workers=0, so no worker_info
    rank = 0  # no DDP
    seed = 42 + worker_id + 1337 * rank
    rng = random.Random(seed)
    shard_filenames = [shard_path]  # shard_filenames[:1], the val split
    size = os.path.getsize(shard_path)
    if size % 2:
        sys.exit(f"{shard_path}: not a whole number of uint16 ids")
    starts = []
    while len(starts) < count:  # while True, until count windows
        rng.shuffle(shard_filenames)
        for shard in shard_filenames:
            m_len = size // 2  # len(np.memmap(shard, dtype=np.uint16))
            num_batches = m_len // max_seq_len
            num_batches -= 1  # drop the last partial batch
            assert num_batches > 0, "this shard is way too small? investigate."
            ixs = list(range(num_batches))
            rng.shuffle(ixs)
            for ix in ixs:
                start = ix * max_seq_len
                end = start + max_seq_len + 1
                assert end <= m_len
                starts.append(start)
                if len(starts) == count:
                    break
            if len(starts) == count:
                break
    with open(out, "w", encoding="ascii", newline="\n") as o:
        o.write(f"max_seq_len {max_seq_len}\n")
        for s in starts:
            o.write(f"{s}\n")


def train_windows(shard_path, count, out):
    # PretokDataset.__iter__, lines 185-223, split "train"; the plumbing
    # changes as in windows(): starts kept rather than windows yielded,
    # and the shard's length from its size. The 49 names are only shuffled
    # (the shuffle depends on how many there are, not on what they say);
    # the windows come from shard_path, standing for the first of them.
    max_seq_len = MAX_SEQ_LEN
    worker_id = 0  # train.py: num_workers=0, so no worker_info
    rank = 0  # no DDP
    seed = 42 + worker_id + 1337 * rank
    rng = random.Random(seed)
    shard_filenames = [f"data{k:02d}.bin" for k in range(50)]  # sorted(glob(...))
    shard_filenames = shard_filenames[1:]  # the train split
    size = os.path.getsize(shard_path)
    if size % 2:
        sys.exit(f"{shard_path}: not a whole number of uint16 ids")
    rng.shuffle(shard_filenames)
    first = shard_filenames[0]
    m_len = size // 2  # len(np.memmap(shard, dtype=np.uint16))
    num_batches = m_len // max_seq_len
    num_batches -= 1  # drop the last partial batch
    assert num_batches > 0, "this shard is way too small? investigate."
    if count > num_batches:
        sys.exit(f"{shard_path}, standing for {first}, has {num_batches} windows; "
                 f"{count} would read on into {shard_filenames[1]}")
    ixs = list(range(num_batches))
    rng.shuffle(ixs)
    starts = []
    for ix in ixs[:count]:
        start = ix * max_seq_len
        end = start + max_seq_len + 1
        assert end <= m_len
        starts.append(start)
    with open(out, "w", encoding="ascii", newline="\n") as o:
        o.write(f"max_seq_len {max_seq_len}\n")
        for st in starts:
            o.write(f"{st}\n")
    print(f"{count} windows of {shard_path}, standing for {first}", file=sys.stderr)


def train_windows_folder(folder, count, out):
    # PretokDataset.__iter__, lines 185-223, split "train", across the
    # shards: the while True loop as written, the in-place reshuffle of
    # the names included. The plumbing changes as in windows(): starts
    # kept rather than windows yielded, each shard's length from its size;
    # and the names are those sorted(glob) gives once all 50 shards are
    # pretokenized, each looked up in folder when the loop reaches it.
    max_seq_len = MAX_SEQ_LEN
    worker_id = 0  # train.py: num_workers=0, so no worker_info
    rank = 0  # no DDP
    seed = 42 + worker_id + 1337 * rank
    rng = random.Random(seed)
    shard_filenames = [f"data{k:02d}.bin" for k in range(50)]  # sorted(glob(...))
    shard_filenames = shard_filenames[1:]  # the train split
    runs = []  # (shard, its starts), in the order read
    n = 0
    while n < count:  # while True, until count windows
        rng.shuffle(shard_filenames)
        for shard in shard_filenames:
            path = os.path.join(folder, shard)
            if not os.path.isfile(path):
                sys.exit(f"{folder}: {count} windows would read on into {shard}, "
                         f"which isn't there (after {n} windows)")
            size = os.path.getsize(path)
            if size % 2:
                sys.exit(f"{path}: not a whole number of uint16 ids")
            m_len = size // 2  # len(np.memmap(shard, dtype=np.uint16))
            num_batches = m_len // max_seq_len
            num_batches -= 1  # drop the last partial batch
            assert num_batches > 0, "this shard is way too small? investigate."
            ixs = list(range(num_batches))
            rng.shuffle(ixs)
            starts = []
            for ix in ixs:
                start = ix * max_seq_len
                end = start + max_seq_len + 1
                assert end <= m_len
                starts.append(start)
                n += 1
                if n == count:
                    break
            runs.append((shard, starts))
            if n == count:
                break
    with open(out, "w", encoding="ascii", newline="\n") as o:
        o.write(f"max_seq_len {max_seq_len}\n")
        for shard, starts in runs:
            o.write(f"shard {shard}\n")
            for st in starts:
                o.write(f"{st}\n")
    print(f"{count} windows of {len(runs)} shard readings in {folder}", file=sys.stderr)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) in (3, 4) and a[0] == "stories":
        stories(a[1], a[2], a[3] if len(a) == 4 else None)
    elif len(a) == 4 and a[0] == "windows":
        windows(a[1], int(a[2]), a[3])
    elif len(a) == 4 and a[0] == "train-windows" and os.path.isdir(a[1]):
        train_windows_folder(a[1], int(a[2]), a[3])
    elif len(a) == 4 and a[0] == "train-windows":
        train_windows(a[1], int(a[2]), a[3])
    else:
        sys.exit(__doc__)
