package body Llamada.Training is

   --  Allocated without an initial value, so nothing is built on the
   --  stack, then zero-filled by loops.

   function Zero_Dim_Rows return Dim_Rows_Ref is
      R : constant Dim_Rows_Ref := new Dim_Rows (Position);
   begin
      for Row of R.all loop
         for V of Row loop
            V := 0.0;
         end loop;
      end loop;
      return R;
   end Zero_Dim_Rows;

   function Zero_Hidden_Rows return Hidden_Rows_Ref is
      R : constant Hidden_Rows_Ref := new Hidden_Rows (Position);
   begin
      for Row of R.all loop
         for V of Row loop
            V := 0.0;
         end loop;
      end loop;
      return R;
   end Zero_Hidden_Rows;

   function Zero_Att_Rows return Att_Rows_Ref is
      R : constant Att_Rows_Ref := new Att_Rows (Position);
   begin
      for Row of R.all loop
         for V of Row loop
            V := 0.0;
         end loop;
      end loop;
      return R;
   end Zero_Att_Rows;

   function Zero_Vocab_Rows return Vocab_Rows_Ref is
      R : constant Vocab_Rows_Ref := new Vocab_Rows (Position);
   begin
      for Row of R.all loop
         for V of Row loop
            V := 0.0;
         end loop;
      end loop;
      return R;
   end Zero_Vocab_Rows;

   function Zero_Cache return E.Cache_Ref is
      C : constant E.Cache_Ref := new Cache_Matrix (Position, KV_Index);
   begin
      for V of C.all loop
         V := 0.0;
      end loop;
      return C;
   end Zero_Cache;

   procedure Allocate (A : out Activations) is
   begin
      A.Layers := new Layer_Activations_Array;
      for LA of A.Layers.all loop
         LA.X := Zero_Dim_Rows;
         LA.Xb_Att := Zero_Dim_Rows;
         LA.Q := Zero_Dim_Rows;
         LA.Keys := Zero_Cache;
         LA.Values := Zero_Cache;
         LA.Att := Zero_Att_Rows;
         LA.Xb_Out := Zero_Dim_Rows;
         LA.X_Mid := Zero_Dim_Rows;
         LA.Xb_FFN := Zero_Dim_Rows;
         LA.Hb := Zero_Hidden_Rows;
         LA.Hb2 := Zero_Hidden_Rows;
         LA.H := Zero_Hidden_Rows;
      end loop;
      A.X_Out := Zero_Dim_Rows;
      A.X_Norm := Zero_Dim_Rows;
      A.Logits := Zero_Vocab_Rows;
      A.K := new KV_Vector;
      A.V := new KV_Vector;
      A.Xb := new Dim_Vector;
      for V of A.K.all loop
         V := 0.0;
      end loop;
      A.V.all := A.K.all;
      for V of A.Xb.all loop
         V := 0.0;
      end loop;
   end Allocate;

   procedure Forward
     (W      : E.Weights;
      A      : in out Activations;
      Tokens : Token_Sequence)
   is
      K  : KV_Vector renames A.K.all;
      V  : KV_Vector renames A.V.all;
      Xb : Dim_Vector renames A.Xb.all;
      X0 : Dim_Rows renames A.Layers (Layer_Index'First).X.all;
   begin
      --  Each token's embedding row starts its residual stream.
      for T in Tokens'Range loop
         for J in Dim_Index loop
            X0 (T) (J) := W.Token_Embedding (Tokens (T), J);
         end loop;
      end loop;

      for L in Layer_Index loop
         declare
            LW     : E.Layer_Weights renames W.Layers (L);
            LA     : Layer_Activations renames A.Layers (L);
            Keys   : Cache_Matrix renames LA.Keys.all;
            Values : Cache_Matrix renames LA.Values.all;
            --  This layer's output is the next layer's input.
            X_Next : constant Dim_Rows_Ref :=
              (if L = Layer_Index'Last then A.X_Out
               else A.Layers (L + 1).X);
         begin
            --  Engine.Forward's statements for this layer, at each
            --  position in turn.
            for T in Tokens'Range loop
               --  Attention block: norm, project to q, k, v, rotate q and
               --  k, then attend over this layer's rows 0 .. T.
               RMS_Norm (LA.Xb_Att (T), LA.X (T), LW.RMS_Att.all);
               Matmul (LA.Q (T), LA.Xb_Att (T), LW.Wq.all);
               Matmul (K, LA.Xb_Att (T), LW.Wk.all);
               Matmul (V, LA.Xb_Att (T), LW.Wv.all);
               Rope (LA.Q (T), K, Natural (T), Head_Size);
               for J in KV_Index loop
                  Keys (T, J) := K (J);
                  Values (T, J) := V (J);
               end loop;
               Attention
                 (LA.Xb_Out (T), LA.Att (T), LA.Q (T), Keys, Values,
                  Natural (T), Head_Size);
               Matmul (Xb, LA.Xb_Out (T), LW.Wo.all);
               for J in Dim_Index loop
                  LA.X_Mid (T) (J) := LA.X (T) (J) + Xb (J);
               end loop;

               --  FFN block: norm, gate and up projections, SwiGLU (on a
               --  copy, so the gate before it stays), down.
               RMS_Norm (LA.Xb_FFN (T), LA.X_Mid (T), LW.RMS_FFN.all);
               Matmul (LA.Hb (T), LA.Xb_FFN (T), LW.W1.all);
               Matmul (LA.Hb2 (T), LA.Xb_FFN (T), LW.W3.all);
               LA.H (T) := LA.Hb (T);
               SwiGLU (LA.H (T), LA.Hb2 (T));
               Matmul (Xb, LA.H (T), LW.W2.all);
               for J in Dim_Index loop
                  X_Next (T) (J) := LA.X_Mid (T) (J) + Xb (J);
               end loop;
            end loop;
         end;
      end loop;

      for T in Tokens'Range loop
         RMS_Norm (A.X_Norm (T), A.X_Out (T), W.RMS_Final.all);
         Matmul (A.Logits (T), A.X_Norm (T), W.Classifier.all);
      end loop;
   end Forward;

   procedure Loss
     (A       : Activations;
      Targets : Token_Sequence;
      Losses  : out Position_Values;
      Mean    : out Real)
   is
      Sum : Long_Float := 0.0;
   begin
      for T in Targets'Range loop
         Losses (T) := Cross_Entropy (A.Logits (T), Targets (T));
         Sum := Sum + Long_Float (Losses (T));
      end loop;
      Mean := Real (Sum / Long_Float (Targets'Length));
   end Loss;

end Llamada.Training;
