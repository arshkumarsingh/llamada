with Ada.Streams.Stream_IO;
with Interfaces;

package body Llamada.Tokenizer is

   use Ada.Streams.Stream_IO;
   use type Interfaces.Integer_32;

   BOS : constant := 1;

   procedure Load (T : out Tokenizer; Path : String; Vocab_Size : Positive)
   is
      F      : File_Type;
      S      : Stream_Access;
      Header : Interfaces.Integer_32;
      Length : Interfaces.Integer_32;
   begin
      Open (F, In_File, Path);
      S := Stream (F);

      Interfaces.Integer_32'Read (S, Header);
      T.Max_Token_Length := Natural (Header);
      T.Pieces := new Piece_Array (0 .. Vocab_Size - 1);
      T.Scores := new Vector (0 .. Vocab_Size - 1);

      for I in 0 .. Vocab_Size - 1 loop
         Real'Read (S, T.Scores (I));
         Interfaces.Integer_32'Read (S, Length);
         if Length < 0 then
            raise Format_Error with
              Path & ": token" & Natural'Image (I) & " has a negative length";
         end if;
         T.Pieces (I) := new String (1 .. Natural (Length));
         String'Read (S, T.Pieces (I).all);
      end loop;

      Close (F);
   exception
      when End_Error =>
         Close (F);
         raise Format_Error with
           Path & " ends before" & Positive'Image (Vocab_Size) & " tokens";
      when others =>
         if Is_Open (F) then
            Close (F);
         end if;
         raise;
   end Load;

   function Vocab_Size (T : Tokenizer) return Natural is
     (if T.Pieces = null then 0 else T.Pieces'Length);

   function Is_Hex (C : Character) return Boolean is
     (C in '0' .. '9' | 'A' .. 'F' | 'a' .. 'f');

   function Hex_Value (C : Character) return Natural is
     (case C is
         when '0' .. '9' => Character'Pos (C) - Character'Pos ('0'),
         when 'A' .. 'F' => Character'Pos (C) - Character'Pos ('A') + 10,
         when others     => Character'Pos (C) - Character'Pos ('a') + 10);

   --  What run.c's sscanf (piece, "<0x%02hhX>", &byte_val) == 1 accepts:
   --  "<0x" then one or two hex digits.  sscanf counts the conversion as
   --  soon as the digits are read, so what follows (the closing '>'
   --  included) does not matter.  This covers the pieces tokenizer.bin
   --  actually has; %X's rarer inputs (leading blanks, a sign, a second
   --  "0x") are not reproduced.
   function Byte_Value (Piece : String; Value : out Natural) return Boolean
   is
      P : constant Integer := Piece'First;
   begin
      Value := 0;
      if Piece'Length < 4
        or else Piece (P .. P + 2) /= "<0x"
        or else not Is_Hex (Piece (P + 3))
      then
         return False;
      end if;
      Value := Hex_Value (Piece (P + 3));
      if Piece'Length >= 5 and then Is_Hex (Piece (P + 4)) then
         Value := Value * 16 + Hex_Value (Piece (P + 4));
      end if;
      return True;
   end Byte_Value;

   --  S as C sees it: run.c's pieces are C strings, which end at the first
   --  NUL byte.  So "<0x00>" decodes to the empty string, not to one NUL.
   function C_String (S : String) return String is
   begin
      for K in S'Range loop
         if S (K) = ASCII.NUL then
            return S (S'First .. K - 1);
         end if;
      end loop;
      return S;
   end C_String;

   function Decode (T : Tokenizer; Prev, Token : Natural) return String is
      Piece : String renames T.Pieces (Token).all;
      First : Positive := Piece'First;
      Value : Natural;
   begin
      --  After BOS, sentencepiece's decoder strips the leading space.
      if Prev = BOS
        and then Piece'Length > 0
        and then Piece (Piece'First) = ' '
      then
         First := First + 1;
      end if;

      if Byte_Value (Piece (First .. Piece'Last), Value) then
         return C_String ((1 => Character'Val (Value)));
      end if;
      return C_String (Piece (First .. Piece'Last));
   end Decode;

   --  isprint and isspace as in the "C" locale, which run.c never leaves.
   --  Not Ada.Characters.Handling: its Latin-1 rules count 16#A0# ..
   --  16#FF# as graphic, and C does not.
   function C_Isprint (C : Character) return Boolean is (C in ' ' .. '~');

   function C_Isspace (C : Character) return Boolean is
     (C = ' ' or else C in ASCII.HT .. ASCII.CR);

   function Printable (Piece : String) return String is
     (if Piece'Length = 1
        and then not (C_Isprint (Piece (Piece'First))
                      or else C_Isspace (Piece (Piece'First)))
      then ""
      else Piece);

end Llamada.Tokenizer;
