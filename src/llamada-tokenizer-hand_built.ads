--  Tokenizers from a vocabulary written out by hand rather than read from
--  a file, for checking paths that tokenizer.bin never takes.
package Llamada.Tokenizer.Hand_Built is

   type Text_Access is access constant String;
   type Text_Array is array (Natural range <>) of Text_Access;

   --  Pieces (I) and Scores (I) become token I's, as if loaded.  Pieces
   --  must be unique, like a real vocabulary's.
   procedure Build (T : out Tokenizer; Pieces : Text_Array; Scores : Vector)
     with Pre => Pieces'Length > 0
                 and then Pieces'First = 0
                 and then Scores'First = 0
                 and then Scores'Length = Pieces'Length
                 and then (for all P of Pieces => P /= null);

end Llamada.Tokenizer.Hand_Built;
