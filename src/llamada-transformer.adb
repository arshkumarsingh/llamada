with Llamada.Kernels;

package body Llamada.Transformer is

   use Llamada.Kernels;
   use Llamada.Model;

   --  Filled by a loop, not an aggregate, so nothing is built on the stack.
   function Zero_Vector (Length : Positive) return Vector_Access is
      Result : constant Vector_Access := new Vector (0 .. Length - 1);
   begin
      for E of Result.all loop
         E := 0.0;
      end loop;
      return Result;
   end Zero_Vector;

   function Zero_Matrix (Rows, Cols : Positive) return Matrix_Access is
      Result : constant Matrix_Access :=
        new Matrix (0 .. Rows - 1, 0 .. Cols - 1);
   begin
      for E of Result.all loop
         E := 0.0;
      end loop;
      return Result;
   end Zero_Matrix;

   procedure Allocate (S : out Run_State; C : Config) is
   begin
      S.X      := Zero_Vector (C.Dim);
      S.Xb     := Zero_Vector (C.Dim);
      S.Xb2    := Zero_Vector (C.Dim);
      S.Hb     := Zero_Vector (C.Hidden_Dim);
      S.Hb2    := Zero_Vector (C.Hidden_Dim);
      S.Q      := Zero_Vector (C.Dim);
      S.K      := Zero_Vector (KV_Dim (C));
      S.V      := Zero_Vector (KV_Dim (C));
      S.Att    := Zero_Vector (C.N_Heads * C.Seq_Len);
      S.Logits := Zero_Vector (C.Vocab_Size);

      S.Key_Cache := new Cache_Array (0 .. C.N_Layers - 1);
      S.Value_Cache := new Cache_Array (0 .. C.N_Layers - 1);
      for L in 0 .. C.N_Layers - 1 loop
         S.Key_Cache (L) := Zero_Matrix (C.Seq_Len, KV_Dim (C));
         S.Value_Cache (L) := Zero_Matrix (C.Seq_Len, KV_Dim (C));
      end loop;
   end Allocate;

   procedure Forward
     (CP    : Checkpoint;
      S     : in out Run_State;
      Token : Natural;
      Pos   : Natural)
   is
      W   : Weights renames CP.W;
      HS  : constant Positive := Head_Size (CP.Cfg);
      X   : Vector renames S.X.all;
      Xb  : Vector renames S.Xb.all;
      Xb2 : Vector renames S.Xb2.all;
      Hb  : Vector renames S.Hb.all;
      Hb2 : Vector renames S.Hb2.all;
      Q   : Vector renames S.Q.all;
      K   : Vector renames S.K.all;
      V   : Vector renames S.V.all;
   begin
      --  The token's embedding row starts the residual stream.
      for J in X'Range loop
         X (J) := W.Token_Embedding (Token, J);
      end loop;

      for L in W.Layers'Range loop
         declare
            LW     : Layer_Weights renames W.Layers (L);
            Keys   : Matrix renames S.Key_Cache (L).all;
            Values : Matrix renames S.Value_Cache (L).all;
         begin
            --  Attention block: norm, project to q, k, v, rotate q and k.
            RMS_Norm (Xb, X, LW.RMS_Att.all);
            Matmul (Q, Xb, LW.Wq.all);
            Matmul (K, Xb, LW.Wk.all);
            Matmul (V, Xb, LW.Wv.all);
            Rope (Q, K, Pos, HS);

            --  run.c computes k and v straight into this position's cache
            --  row; a matrix row is not a Vector in Ada, so copy them in.
            --  Copying is exact, so the bits are the same.
            for J in K'Range loop
               Keys (Pos, J) := K (J);
               Values (Pos, J) := V (J);
            end loop;

            Attention (Xb, S.Att.all, Q, Keys, Values, Pos, HS);
            Matmul (Xb2, Xb, LW.Wo.all);
            for J in X'Range loop
               X (J) := X (J) + Xb2 (J);
            end loop;

            --  FFN block: norm, gate and up projections, SwiGLU, down.
            RMS_Norm (Xb, X, LW.RMS_FFN.all);
            Matmul (Hb, Xb, LW.W1.all);
            Matmul (Hb2, Xb, LW.W3.all);
            SwiGLU (Hb, Hb2);
            Matmul (Xb, Hb, LW.W2.all);
            for J in X'Range loop
               X (J) := X (J) + Xb (J);
            end loop;
         end;
      end loop;

      RMS_Norm (X, W.RMS_Final.all);
      Matmul (S.Logits.all, X, W.Classifier.all);
   end Forward;

end Llamada.Transformer;
