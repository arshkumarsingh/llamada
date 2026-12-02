package body Llamada.Tokenizer.Hand_Built is

   procedure Build (T : out Tokenizer; Pieces : Text_Array; Scores : Vector)
   is
   begin
      T.Pieces := new Piece_Array (Pieces'Range);
      T.Scores := new Vector'(Scores);
      for I in Pieces'Range loop
         T.Pieces (I) := new String'(C_String (Pieces (I).all));
      end loop;
      Index (T);
   end Build;

end Llamada.Tokenizer.Hand_Built;
