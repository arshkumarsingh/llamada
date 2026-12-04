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

   --  Where each window starts in a shard.
   type Start_Array is array (Positive range <>) of Natural;
   type Start_Array_Ref is access Start_Array;

   --  A windows file from tinystories_ref.py: "max_seq_len <n>", then one
   --  start a line.  Window K is the Max_Seq_Len + 1 ids from Starts (K).
   procedure Read_Windows
     (Path        : String;
      Max_Seq_Len : out Positive;
      Starts      : out Start_Array_Ref);

end Llamada.Data;
