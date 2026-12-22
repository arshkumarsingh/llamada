with Ada.Containers.Indefinite_Vectors;
with Ada.Containers.Vectors;
with Interfaces;

with Llamada.Tokenizer;

--  The TinyStories data that train.py trains and evaluates on, as llamada
--  reads it.  tools/tinystories_ref.py does what needs Python's own
--  functions: it takes the stories out of a shard's JSON (json.load and
--  str.strip), and lists the windows train.py's batches read (Python's
--  random, seeded as train.py seeds it).  The rest is here.
package Llamada.Data is

   Format_Error : exception;

   --  tinystories.py's process_shard, with run.c's encode () where it has
   --  sentencepiece (the user's choice): each story of the file Stories
   --  (UTF-8, each ended by a NUL, from tinystories_ref.py) encoded with
   --  BOS first and no EOS, by up to Workers tasks at once, and the ids
   --  written to the file Shard in story order as little-endian uint16, as
   --  numpy's tobytes () writes np.uint16.  Count is the number of stories,
   --  Ids the number of ids written.  scripts/check.ps1, piece "stories",
   --  compares Shard with what run.c's encode () gives, byte for byte.
   procedure Pretokenize
     (T       : Tokenizer.Tokenizer;
      Stories : String;
      Shard   : String;
      Workers : Positive;
      Count   : out Natural;
      Ids     : out Natural)
     with Pre => Tokenizer.Vocab_Size (T) > 0;

   --  A pretokenized shard's ids, Ids (0) its first.
   type Id_Array is array (Natural range <>) of Interfaces.Unsigned_16;
   type Id_Array_Ref is access Id_Array;

   --  Read a whole shard.
   procedure Read_Shard (Path : String; Ids : out Id_Array_Ref);

   --  Where each window starts in its shard, as a windows file gives it.
   type Start_Array is array (Positive range <>) of Natural;
   type Start_Array_Ref is access Start_Array;

   --  Where each window starts in the ids Read_Shards read, which training
   --  and evaluation take: a type of its own, so that a window's start in
   --  its shard can't be passed for it (the two differ past the first
   --  shard of a folder).
   type Offset_Array is array (Positive range <>) of Natural;
   type Offset_Array_Ref is access Offset_Array;

   package Name_Vectors is new Ada.Containers.Indefinite_Vectors
     (Positive, String);

   --  Windows First .. Last (of the file's, in order; First the previous
   --  run's Last + 1) are in shard Shard of the file's Names.
   type Shard_Run is record
      Shard : Positive;
      First : Positive;
      Last  : Positive;
   end record;

   package Run_Vectors is new Ada.Containers.Vectors (Positive, Shard_Run);

   --  The shards a windows file names, in the order it first names them
   --  (each once), and which windows are in which.  No names for a file
   --  of one shard's windows, which names none.
   type Shard_List is record
      Names : Name_Vectors.Vector;
      Runs  : Run_Vectors.Vector;
   end record;

   --  A windows file from tinystories_ref.py: "max_seq_len <n>", then one
   --  start a line, the windows in order.  A file of windows across shards
   --  (train-windows on a folder) puts "shard <name>" before each shard's
   --  starts, a shard named again when the windows come back to it (the
   --  next pass over the split); Shards then lists them.  Window K is the
   --  Max_Seq_Len + 1 ids from Starts (K) of its shard.
   procedure Read_Windows
     (Path        : String;
      Max_Seq_Len : out Positive;
      Starts      : out Start_Array_Ref;
      Shards      : out Shard_List);

   --  The ids of the windows Read_Windows read from the file Windows, and
   --  where each starts in them.  Where is the shard, or, for a file that
   --  names its shards, the folder that holds them; Ids is then their ids
   --  one shard after another, each shard once, in Shards' order, and
   --  Offsets (K) is Starts (K) moved by where window K's shard begins
   --  (for one shard, Starts (K)).  Each window must end within its shard
   --  (tinystories.py asserts it), so that none reads on into the next.
   --  Raises Format_Error for a folder where the file names no shard, a
   --  file where it names some, a named shard that isn't there or is not
   --  a whole number of ids, more ids than Natural holds, or a window that
   --  runs past its shard.
   procedure Read_Shards
     (Where       : String;
      Windows     : String;
      Max_Seq_Len : Positive;
      Shards      : Shard_List;
      Starts      : Start_Array;
      Offsets     : out Offset_Array_Ref;
      Ids         : out Id_Array_Ref);

end Llamada.Data;
