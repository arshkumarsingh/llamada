with System;

package body Llamada.Engine is

   use type Llamada.Model.Config;

   --  Allocate without an initial value (nothing built on the stack), then
   --  read the file's floats straight into the array.
   generic
      type Row_Index is range <>;
      type Col_Index is range <>;
      type Matrix_Type is
        array (Row_Index range <>, Col_Index range <>) of Real;
      type Matrix_Ref is access Matrix_Type;
   function Read_Matrix (R : in out Model.Reader) return Matrix_Ref;

   function Read_Matrix (R : in out Model.Reader) return Matrix_Ref is
      M : constant Matrix_Ref := new Matrix_Type (Row_Index, Col_Index);
   begin
      Model.Read_Floats (R, M.all'Address, M'Length (1) * M'Length (2));
      return M;
   end Read_Matrix;

   function Read_Dim_Dim is new Read_Matrix
     (Dim_Index, Dim_Index, Dim_Dim_Matrix, Dim_Dim_Ref);
   function Read_KV_Dim is new Read_Matrix
     (KV_Index, Dim_Index, KV_Dim_Matrix, KV_Dim_Ref);
   function Read_Hidden_Dim is new Read_Matrix
     (Hidden_Index, Dim_Index, Hidden_Dim_Matrix, Hidden_Dim_Ref);
   function Read_Dim_Hidden is new Read_Matrix
     (Dim_Index, Hidden_Index, Dim_Hidden_Matrix, Dim_Hidden_Ref);
   function Read_Vocab_Dim is new Read_Matrix
     (Vocab_Index, Dim_Index, Vocab_Dim_Matrix, Vocab_Dim_Ref);

   function Read_Dim (R : in out Model.Reader) return Dim_Ref is
      V : constant Dim_Ref := new Dim_Vector;
   begin
      Model.Read_Floats (R, V.all'Address, V'Length);
      return V;
   end Read_Dim;

   procedure Read_Weights (R : in out Model.Reader; W : out Weights) is

      procedure Embedding (R : in out Model.Reader) is
      begin
         W.Token_Embedding := Read_Vocab_Dim (R);
      end Embedding;

      procedure Layer_Norm
        (R : in out Model.Reader; T : Model.Norm_Tensor; Layer : Natural)
      is
         LW : Layer_Weights renames W.Layers (Layer_Index (Layer));
      begin
         case T is
            when Model.RMS_Att => LW.RMS_Att := Read_Dim (R);
            when Model.RMS_FFN => LW.RMS_FFN := Read_Dim (R);
         end case;
      end Layer_Norm;

      procedure Layer_Weight
        (R : in out Model.Reader; T : Model.Matrix_Tensor; Layer : Natural)
      is
         LW : Layer_Weights renames W.Layers (Layer_Index (Layer));
      begin
         case T is
            when Model.Wq => LW.Wq := Read_Dim_Dim (R);
            when Model.Wk => LW.Wk := Read_KV_Dim (R);
            when Model.Wv => LW.Wv := Read_KV_Dim (R);
            when Model.Wo => LW.Wo := Read_Dim_Dim (R);
            when Model.W1 => LW.W1 := Read_Hidden_Dim (R);
            when Model.W2 => LW.W2 := Read_Dim_Hidden (R);
            when Model.W3 => LW.W3 := Read_Hidden_Dim (R);
         end case;
      end Layer_Weight;

      procedure Final_Norm (R : in out Model.Reader) is
      begin
         W.RMS_Final := Read_Dim (R);
      end Final_Norm;

      procedure Classifier (R : in out Model.Reader) is
      begin
         W.Classifier := Read_Vocab_Dim (R);
      end Classifier;

      procedure Read_All is new Model.Read_Tensors
        (Embedding, Layer_Norm, Layer_Weight, Final_Norm, Classifier);
   begin
      W.Layers := new Layer_Array;
      Read_All (R, S.Cfg);
      if S.Cfg.Shared_Classifier then
         W.Classifier := W.Token_Embedding;
      end if;
   end Read_Weights;

   procedure Load (Path : String; W : out Weights; Rope : out Vector_Access)
   is
      R   : Model.Reader;
      Cfg : Model.Config;
   begin
      Model.Open (R, Path, Cfg);
      if Cfg /= S.Cfg then
         raise Model.Format_Error with
           Path & ": not the checkpoint these shapes were made for";
      end if;
      Model.Keep_Rope (R);
      Read_Weights (R, W);
      Rope := Model.Rope (R);
      Model.Close (R);
   exception
      when others =>
         Model.Abandon (R);
         raise;
   end Load;

   procedure Load (Path : String; W : out Weights) is
      R   : Model.Reader;
      Cfg : Model.Config;
   begin
      Model.Open (R, Path, Cfg);
      if Cfg /= S.Cfg then
         raise Model.Format_Error with
           Path & ": not the checkpoint these shapes were made for";
      end if;
      Read_Weights (R, W);
      Model.Close (R);
   exception
      when others =>
         Model.Abandon (R);
         raise;
   end Load;

   --  Every tensor of X in the checkpoint's order (run.c's
   --  memory_map_weights, as Model.Read_Tensors reads them), each once:
   --  Each (its first float's address, its length), and Rope_Tables after
   --  the final norm, where a checkpoint has them.
   generic
      with procedure Each (Address : System.Address; Count : Positive);
      with procedure Rope_Tables is null;
   procedure Visit (X : Weights);

   procedure Visit (X : Weights) is
      E : Vocab_Dim_Matrix renames X.Token_Embedding.all;
      C : Vocab_Dim_Matrix renames X.Classifier.all;
   begin
      Each (E'Address, E'Length (1) * E'Length (2));
      for T of Model.File_Order loop
         for LW of X.Layers.all loop
            case T is
               when Model.RMS_Att =>
                  Each (LW.RMS_Att.all'Address, LW.RMS_Att'Length);
               when Model.RMS_FFN =>
                  Each (LW.RMS_FFN.all'Address, LW.RMS_FFN'Length);
               when Model.Wq =>
                  Each (LW.Wq.all'Address,
                        LW.Wq'Length (1) * LW.Wq'Length (2));
               when Model.Wk =>
                  Each (LW.Wk.all'Address,
                        LW.Wk'Length (1) * LW.Wk'Length (2));
               when Model.Wv =>
                  Each (LW.Wv.all'Address,
                        LW.Wv'Length (1) * LW.Wv'Length (2));
               when Model.Wo =>
                  Each (LW.Wo.all'Address,
                        LW.Wo'Length (1) * LW.Wo'Length (2));
               when Model.W1 =>
                  Each (LW.W1.all'Address,
                        LW.W1'Length (1) * LW.W1'Length (2));
               when Model.W2 =>
                  Each (LW.W2.all'Address,
                        LW.W2'Length (1) * LW.W2'Length (2));
               when Model.W3 =>
                  Each (LW.W3.all'Address,
                        LW.W3'Length (1) * LW.W3'Length (2));
            end case;
         end loop;
      end loop;
      Each (X.RMS_Final.all'Address, X.RMS_Final'Length);
      Rope_Tables;
      if X.Classifier /= X.Token_Embedding then
         Each (C'Address, C'Length (1) * C'Length (2));
      end if;
   end Visit;

   procedure Write_Tensors
     (F : Ada.Streams.Stream_IO.File_Type; X : Weights)
   is
      procedure Each (Address : System.Address; Count : Positive) is
      begin
         Model.Write_Floats (F, Address, Count);
      end Each;

      procedure Write_All is new Visit (Each);
   begin
      Write_All (X);
   end Write_Tensors;

   procedure Read_Tensors (R : in out Model.Reader; X : Weights) is
      procedure Each (Address : System.Address; Count : Positive) is
      begin
         Model.Read_Floats (R, Address, Count);
      end Each;

      procedure Read_All is new Visit (Each);
   begin
      Read_All (X);
   end Read_Tensors;

   function Not_Negative (X : Weights) return Boolean is
      All_Of : Boolean := True;

      --  Read as bits: a development build checks a float's validity
      --  before comparing it, and would raise on a NaN or an infinity.
      type Word_Array is array (Natural range <>) of Interfaces.Unsigned_32;

      procedure Each (Address : System.Address; Count : Positive) is
         use type Interfaces.Unsigned_32;
         Words : constant Word_Array (0 .. Count - 1)
           with Import, Address => Address;
      begin
         for B of Words loop
            --  V >= 0.0: +0.0 up to +infinity, or -0.0.
            All_Of := All_Of
              and then (B <= 16#7F80_0000# or else B = 16#8000_0000#);
         end loop;
      end Each;

      procedure Check_All is new Visit (Each);
   begin
      Check_All (X);
      return All_Of;
   end Not_Negative;

   procedure Write_Tensors (File_Name : String; X : Weights) is
      package SIO renames Ada.Streams.Stream_IO;
      F : SIO.File_Type;
   begin
      SIO.Create (F, SIO.Out_File, File_Name);
      Write_Tensors (F, X);
      SIO.Close (F);
   exception
      when others =>
         if SIO.Is_Open (F) then
            SIO.Close (F);
         end if;
         raise;
   end Write_Tensors;

   procedure Write_Checkpoint
     (F    : Ada.Streams.Stream_IO.File_Type;
      W    : Weights;
      Rope : Vector_Access)
   is
      procedure Each (Address : System.Address; Count : Positive) is
      begin
         Model.Write_Floats (F, Address, Count);
      end Each;

      procedure Tables is
      begin
         Model.Write_Floats (F, Rope.all'Address, Rope'Length);
      end Tables;

      procedure Write_All is new Visit (Each, Tables);
   begin
      Model.Write_Header (F, S.Cfg);
      Write_All (W);
   end Write_Checkpoint;

   procedure Allocate (St : out Run_State) is
      --  Filled by loops, not aggregates, so nothing is built on the stack.
      function Zero_Cache return Cache_Ref is
         C : constant Cache_Ref := new Cache_Matrix (Position, KV_Index);
      begin
         for E of C.all loop
            E := 0.0;
         end loop;
         return C;
      end Zero_Cache;
   begin
      St.X := new Dim_Vector;
      St.Xb := new Dim_Vector;
      St.Xb2 := new Dim_Vector;
      St.Q := new Dim_Vector;
      St.Hb := new Hidden_Vector;
      St.Hb2 := new Hidden_Vector;
      St.K := new KV_Vector;
      St.V := new KV_Vector;
      St.Att := new Att_Vector;
      St.Logits := new Vocab_Vector;
      for V of St.X.all loop
         V := 0.0;
      end loop;
      St.Xb.all := St.X.all;
      St.Xb2.all := St.X.all;
      St.Q.all := St.X.all;
      for V of St.Hb.all loop
         V := 0.0;
      end loop;
      St.Hb2.all := St.Hb.all;
      for V of St.K.all loop
         V := 0.0;
      end loop;
      St.V.all := St.K.all;
      for V of St.Att.all loop
         V := 0.0;
      end loop;
      for V of St.Logits.all loop
         V := 0.0;
      end loop;

      St.Key_Cache := new Cache_Array;
      St.Value_Cache := new Cache_Array;
      for L in Layer_Index loop
         St.Key_Cache (L) := Zero_Cache;
         St.Value_Cache (L) := Zero_Cache;
      end loop;
   end Allocate;

   procedure Forward
     (W     : Weights;
      St    : in out Run_State;
      Token : Vocab_Index;
      Pos   : Position)
   is
      X   : Dim_Vector renames St.X.all;
      Xb  : Dim_Vector renames St.Xb.all;
      Xb2 : Dim_Vector renames St.Xb2.all;
      Hb  : Hidden_Vector renames St.Hb.all;
      Hb2 : Hidden_Vector renames St.Hb2.all;
      Q   : Dim_Vector renames St.Q.all;
      K   : KV_Vector renames St.K.all;
      V   : KV_Vector renames St.V.all;
      Att : Att_Vector renames St.Att.all;
   begin
      --  The token's embedding row starts the residual stream.
      for J in Dim_Index loop
         X (J) := W.Token_Embedding (Token, J);
      end loop;

      for L in Layer_Index loop
         declare
            LW     : Layer_Weights renames W.Layers (L);
            Keys   : Cache_Matrix renames St.Key_Cache (L).all;
            Values : Cache_Matrix renames St.Value_Cache (L).all;
         begin
            --  Attention block: norm, project to q, k, v, rotate q and k.
            RMS_Norm (Xb, X, LW.RMS_Att.all);
            Matmul (Q, Xb, LW.Wq.all);
            Matmul (K, Xb, LW.Wk.all);
            Matmul (V, Xb, LW.Wv.all);
            Rope (Q, K, Natural (Pos), Head_Size);

            --  run.c computes k and v straight into this position's cache
            --  row; a matrix row is not a vector in Ada, so copy them in.
            --  Copying is exact, so the bits are the same.
            for J in KV_Index loop
               Keys (Pos, J) := K (J);
               Values (Pos, J) := V (J);
            end loop;

            Attention (Xb, Att, Q, Keys, Values, Natural (Pos), Head_Size);
            Matmul (Xb2, Xb, LW.Wo.all);
            for J in Dim_Index loop
               X (J) := X (J) + Xb2 (J);
            end loop;

            --  FFN block: norm, gate and up projections, SwiGLU, down.
            RMS_Norm (Xb, X, LW.RMS_FFN.all);
            Matmul (Hb, Xb, LW.W1.all);
            Matmul (Hb2, Xb, LW.W3.all);
            SwiGLU (Hb, Hb2);
            Matmul (Xb, Hb, LW.W2.all);
            for J in Dim_Index loop
               X (J) := X (J) + Xb (J);
            end loop;
         end;
      end loop;

      RMS_Norm (X, W.RMS_Final.all);
      Matmul (St.Logits.all, X, W.Classifier.all);
   end Forward;

end Llamada.Engine;
