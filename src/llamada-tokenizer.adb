with Ada.Containers.Generic_Array_Sort;
with Ada.Streams.Stream_IO;
with Ada.Unchecked_Deallocation;
with Interfaces;

package body Llamada.Tokenizer is

   use Ada.Streams.Stream_IO;
   use type Interfaces.Integer_32;

   --  str_lookup's answer when a string is not in the vocabulary.
   Not_Found : constant := -1;

   --  Encode's lookups of adjacent pairs: an id, or Not_Found.
   type Pair_Ids is array (Natural range <>) of Integer;
   type Pair_Ids_Access is access Pair_Ids;
   procedure Free is new Ada.Unchecked_Deallocation
     (Pair_Ids, Pair_Ids_Access);

   --  run.c's pieces are C strings, which end at the first NUL byte.  So
   --  "<0x00>" decodes to the empty string, not to one NUL.
   function C_String (S : String) return String is
   begin
      for K in S'Range loop
         if S (K) = ASCII.NUL then
            return S (S'First .. K - 1);
         end if;
      end loop;
      return S;
   end C_String;

   procedure Index (T : in out Tokenizer) is
      --  run.c's compare_tokens is strcmp, which orders bytes as unsigned
      --  values; so does Ada's "<" on String, Character'Pos being 0 ..
      --  255.  A proper prefix sorts first in both.
      function Before (Left, Right : Natural) return Boolean is
        (T.Pieces (Left).all < T.Pieces (Right).all);

      procedure Sort is new Ada.Containers.Generic_Array_Sort
        (Index_Type   => Natural,
         Element_Type => Natural,
         Array_Type   => Id_Array,
         "<"          => Before);
   begin
      T.Sorted := new Id_Array (T.Pieces'Range);
      T.Longest := 0;
      for Id in T.Pieces'Range loop
         T.Sorted (Id) := Id;
         T.Longest := Natural'Max (T.Longest, T.Pieces (Id)'Length);
      end loop;
      Sort (T.Sorted.all);
   end Index;

   procedure Load (T : out Tokenizer; Path : String; Vocab_Size : Positive)
   is
      F      : File_Type;
      S      : Stream_Access;
      Header : Interfaces.Integer_32;
      Length : Interfaces.Integer_32;
   begin
      Open (F, In_File, Path);
      S := Stream (F);

      --  max_token_length: run.c sizes a buffer with it; Index measures
      --  the pieces instead.
      Interfaces.Integer_32'Read (S, Header);
      T.Pieces := new Piece_Array (0 .. Vocab_Size - 1);
      T.Scores := new Vector (0 .. Vocab_Size - 1);

      for I in 0 .. Vocab_Size - 1 loop
         Real'Read (S, T.Scores (I));
         Interfaces.Integer_32'Read (S, Length);
         if Length < 0 then
            raise Format_Error with
              Path & ": token" & Natural'Image (I) & " has a negative length";
         end if;
         declare
            Bytes : String (1 .. Natural (Length));
         begin
            String'Read (S, Bytes);
            T.Pieces (I) := new String'(C_String (Bytes));
         end;
      end loop;

      Close (F);
      Index (T);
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

   function Piece (T : Tokenizer; Token : Natural) return String is
     (T.Pieces (Token).all);

   --  run.c's str_lookup: the id whose piece is exactly S, or Not_Found.
   --  A binary search over Sorted, as bsearch does; pieces are unique, so
   --  any search finds the same id.
   function Lookup (T : Tokenizer; S : String) return Integer is
      Low  : Integer := T.Sorted'First;
      High : Integer := T.Sorted'Last;
   begin
      while Low <= High loop
         declare
            Mid : constant Natural := Low + (High - Low) / 2;
            Id  : constant Natural := T.Sorted (Mid);
         begin
            if S = T.Pieces (Id).all then
               return Id;
            elsif S < T.Pieces (Id).all then
               High := Mid - 1;
            else
               Low := Mid + 1;
            end if;
         end;
      end loop;
      return Not_Found;
   end Lookup;

   --  A UTF-8 continuation byte, 2#10xx_xxxx#.  run.c tests
   --  (*c & 0xC0) == 0x80 on a signed char; the low eight bits, and so
   --  the answer, are the same.
   function Is_Continuation (C : Character) return Boolean is
     (Character'Pos (C) in 16#80# .. 16#BF#);

   procedure Encode
     (T       : Tokenizer;
      Text    : String;
      Add_BOS : Boolean;
      Add_EOS : Boolean;
      Tokens  : out Token_Array;
      Count   : out Natural)
   is
      Source : constant String := C_String (Text);

      --  run.c's tokens[] and *n_tokens, with Tokens'First as tokens[0].
      F : constant Positive := Tokens'First;
      N : Natural := 0;

      procedure Push (Id : Natural) is
      begin
         Tokens (F + N) := Id;
         N := N + 1;
      end Push;

      --  run.c's str_buffer, split in two: one UTF-8 character (at most
      --  four bytes, run.c's str_len < 4) and one merge candidate (two
      --  pieces).
      Codepoint : String (1 .. 4);
      Len       : Natural := 0;
      Pair      : String (1 .. 2 * T.Longest);
   begin
      if Add_BOS then
         Push (BOS);
      end if;

      --  sentencepiece's add_dummy_prefix: a space in front of any
      --  non-empty text, as its own token to start with.
      if Source'Length > 0 then
         declare
            Space : constant Integer := Lookup (T, " ");
         begin
            if Space = Not_Found then
               raise Format_Error with "the vocabulary has no "" "" piece";
            end if;
            Push (Space);
         end;
      end if;

      --  One token per UTF-8 character, or one per byte for characters
      --  the vocabulary lacks.
      for K in Source'Range loop
         --  A byte that does not continue a character starts a new one.
         if not Is_Continuation (Source (K)) then
            Len := 0;
         end if;
         Len := Len + 1;
         Codepoint (Len) := Source (K);

         --  Read on while the next byte continues this character (run.c
         --  looks at the byte after the last, its terminating NUL, which
         --  never does), up to four bytes.
         if not (K < Source'Last
                 and then Is_Continuation (Source (K + 1))
                 and then Len < 4)
         then
            declare
               Id : constant Integer := Lookup (T, Codepoint (1 .. Len));
            begin
               if Id /= Not_Found then
                  Push (Id);
               else
                  --  Byte fallback: byte B is token B + 3, after <unk>,
                  --  <s> and </s>.
                  for B of Codepoint (1 .. Len) loop
                     Push (Character'Pos (B) + 3);
                  end loop;
               end if;
            end;
            --  A stray continuation byte next starts afresh.
            Len := 0;
         end if;
      end loop;

      --  Merge the best adjacent pair until none is in the vocabulary.
      --  Pairs are the stored pieces side by side, BOS included (a byte
      --  token contributes its text, "<0x0A>", not the byte).
      --
      --  run.c looks every pair up again in every round, which makes a
      --  story cost about the square of its length.  Ids (I) keeps the
      --  lookup of pair (I, I + 1) instead.  A merge at Best_Idx changes
      --  only the two pairs that hold the merged token, Best_Idx - 1 and
      --  Best_Idx, which are looked up again; every later pair is the
      --  same two tokens one place down, so its id moves down with them.
      --  Ids is then what run.c's lookups would give, and the scan over
      --  it is run.c's (the same order, the same -1e10 start, strictly
      --  greater), so each round merges the pair run.c merges and the
      --  tokens are run.c's.  On the heap: one Integer a token, for text
      --  of any length.
      declare
         Ids : Pair_Ids_Access := new Pair_Ids (0 .. N - 2);

         --  run.c's lookup of pair (I, I + 1).
         function Pair_Id (I : Natural) return Integer is
            A : String renames T.Pieces (Tokens (F + I)).all;
            B : String renames T.Pieces (Tokens (F + I + 1)).all;
            L : constant Natural := A'Length + B'Length;
         begin
            Pair (1 .. A'Length) := A;
            Pair (A'Length + 1 .. L) := B;
            return Lookup (T, Pair (1 .. L));
         end Pair_Id;
      begin
         for I in 0 .. N - 2 loop
            Ids (I) := Pair_Id (I);
         end loop;
         loop
            declare
               Best_Score : Real := -1.0E10;
               Best_Id    : Integer := Not_Found;
               Best_Idx   : Integer := -1;
            begin
               for I in 0 .. N - 2 loop
                  declare
                     Id : constant Integer := Ids (I);
                  begin
                     --  Strictly greater: of equal scores, the leftmost
                     --  pair wins.
                     if Id /= Not_Found and then T.Scores (Id) > Best_Score
                     then
                        Best_Score := T.Scores (Id);
                        Best_Id := Id;
                        Best_Idx := I;
                     end if;
                  end;
               end loop;

               exit when Best_Idx = -1;

               --  The pair becomes one token; the rest shift down by one,
               --  and so do the pairs after it.
               Tokens (F + Best_Idx) := Best_Id;
               for I in Best_Idx + 1 .. N - 2 loop
                  Tokens (F + I) := Tokens (F + I + 1);
               end loop;
               for I in Best_Idx + 1 .. N - 3 loop
                  Ids (I) := Ids (I + 1);
               end loop;
               N := N - 1;

               --  The merged token's pairs, with its left and right
               --  neighbours, where it has them.
               if Best_Idx > 0 then
                  Ids (Best_Idx - 1) := Pair_Id (Best_Idx - 1);
               end if;
               if Best_Idx < N - 1 then
                  Ids (Best_Idx) := Pair_Id (Best_Idx);
               end if;
            end;
         end loop;
         Free (Ids);
      exception
         when others =>
            Free (Ids);
            raise;
      end;

      --  EOS goes on after merging, so it never merges.
      if Add_EOS then
         Push (EOS);
      end if;
      Count := N;
   end Encode;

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
      return Piece (First .. Piece'Last);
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
