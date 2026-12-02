--  run.c's byte-pair-encoding tokenizer: the vocabulary from
--  tokenizer.bin, text to tokens (Encode) and tokens to the bytes they
--  print (Decode, Printable).
package Llamada.Tokenizer is

   Format_Error : exception;

   type Tokenizer is limited private;

   --  run.c's build_tokenizer: an int32 max_token_length, then for each
   --  token a float32 score, an int32 length and that many bytes.  The
   --  file does not record how many tokens it holds, so the checkpoint
   --  supplies Vocab_Size.  Each piece is kept as C sees it, up to its
   --  first NUL byte.
   procedure Load (T : out Tokenizer; Path : String; Vocab_Size : Positive);

   function Vocab_Size (T : Tokenizer) return Natural;

   --  Token's piece as stored, before any decoding ("<0x0A>", " the").
   function Piece (T : Tokenizer; Token : Natural) return String
     with Pre => Token < Vocab_Size (T);

   --  run.c's encode: Text as token ids, BOS first if Add_BOS and EOS
   --  last if Add_EOS, in the first Count elements of Tokens.  Text is
   --  read as a C string, up to its first NUL.
   --
   --  As in run.c: a " " token goes in front of any non-empty text; each
   --  UTF-8 character becomes its piece if the vocabulary has one, or one
   --  byte token per byte if not; then, until no pair is in the
   --  vocabulary, the adjacent pair whose merged piece scores highest is
   --  merged (the leftmost, on equal scores).
   --
   --  Tokens'Length >= Text'Length + 3 always suffices, as in run.c.
   --  Raises Format_Error for non-empty text if the vocabulary has no
   --  " " piece (where run.c would read outside its arrays).
   procedure Encode
     (T       : Tokenizer;
      Text    : String;
      Add_BOS : Boolean;
      Add_EOS : Boolean;
      Tokens  : out Token_Array;
      Count   : out Natural)
     with Pre  => Vocab_Size (T) > 0
                  and then Tokens'Length >= Text'Length + 3,
          Post => Count <= Tokens'Length;

   --  run.c's decode: Token's piece, without its leading space when Prev
   --  is BOS, or the single raw byte that a piece like "<0x0A>" stands
   --  for.  Read as a C string, so it ends at the first NUL byte: "<0x00>"
   --  decodes to the empty string.
   function Decode (T : Tokenizer; Prev, Token : Natural) return String
     with Pre => Token < Vocab_Size (T);

   --  safe_printf's filter: Piece unchanged, or nothing if it is a single
   --  byte that is neither printable nor whitespace in the C locale (a
   --  raw control byte, say).
   function Printable (Piece : String) return String;

private

   type String_Access is access String;
   type Piece_Array is array (Natural range <>) of String_Access;
   type Piece_Array_Access is access Piece_Array;

   type Id_Array is array (Natural range <>) of Natural;
   type Id_Array_Access is access Id_Array;

   type Tokenizer is limited record
      Pieces  : Piece_Array_Access;
      Scores  : Vector_Access;
      --  Token ids in byte order of their pieces (run.c's sorted_vocab),
      --  for binary search.
      Sorted  : Id_Array_Access;
      --  Length of the longest piece.  run.c sizes its merge buffer from
      --  the file's max_token_length instead; here a wrong header cannot
      --  overflow anything.
      Longest : Natural := 0;
   end record;

   --  S as C sees it, up to its first NUL byte.
   function C_String (S : String) return String;

   --  Fill in Sorted and Longest from Pieces.  Pieces must be unique (as
   --  in tokenizer.bin): with duplicates, which id run.c's bsearch finds
   --  depends on its C library's qsort.
   procedure Index (T : in out Tokenizer);

end Llamada.Tokenizer;
