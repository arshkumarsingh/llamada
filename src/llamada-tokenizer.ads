--  run.c's tokenizer, decoding half: the vocabulary from tokenizer.bin
--  and the bytes each token prints.  Encoding text into tokens (BPE)
--  arrives with prompts in milestone 4.
package Llamada.Tokenizer is

   Format_Error : exception;

   type Tokenizer is limited private;

   --  run.c's build_tokenizer: an int32 max_token_length, then for each
   --  token a float32 score, an int32 length and that many bytes.  The
   --  file does not record how many tokens it holds, so the checkpoint
   --  supplies Vocab_Size.
   procedure Load (T : out Tokenizer; Path : String; Vocab_Size : Positive);

   function Vocab_Size (T : Tokenizer) return Natural;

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

   type Tokenizer is limited record
      Pieces           : Piece_Array_Access;
      Scores           : Vector_Access;  --  for the encoder, milestone 4
      Max_Token_Length : Natural := 0;
   end record;

end Llamada.Tokenizer;
