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

   --  Zero-filled tensors, allocated without an initial value as above.

   function Zero_Dim return E.Dim_Ref is
      R : constant E.Dim_Ref := new Dim_Vector;
   begin
      for V of R.all loop
         V := 0.0;
      end loop;
      return R;
   end Zero_Dim;

   function Zero_KV return E.KV_Ref is
      R : constant E.KV_Ref := new KV_Vector;
   begin
      for V of R.all loop
         V := 0.0;
      end loop;
      return R;
   end Zero_KV;

   function Zero_Hidden return E.Hidden_Ref is
      R : constant E.Hidden_Ref := new Hidden_Vector;
   begin
      for V of R.all loop
         V := 0.0;
      end loop;
      return R;
   end Zero_Hidden;

   function Zero_Vocab return E.Vocab_Ref is
      R : constant E.Vocab_Ref := new Vocab_Vector;
   begin
      for V of R.all loop
         V := 0.0;
      end loop;
      return R;
   end Zero_Vocab;

   function Zero_Att return E.Att_Ref is
      R : constant E.Att_Ref := new Att_Vector;
   begin
      for V of R.all loop
         V := 0.0;
      end loop;
      return R;
   end Zero_Att;

   function Zero_Dim_Dim return E.Dim_Dim_Ref is
      R : constant E.Dim_Dim_Ref := new Dim_Dim_Matrix (Dim_Index, Dim_Index);
   begin
      for V of R.all loop
         V := 0.0;
      end loop;
      return R;
   end Zero_Dim_Dim;

   function Zero_KV_Dim return E.KV_Dim_Ref is
      R : constant E.KV_Dim_Ref := new KV_Dim_Matrix (KV_Index, Dim_Index);
   begin
      for V of R.all loop
         V := 0.0;
      end loop;
      return R;
   end Zero_KV_Dim;

   function Zero_Hidden_Dim return E.Hidden_Dim_Ref is
      R : constant E.Hidden_Dim_Ref :=
        new Hidden_Dim_Matrix (Hidden_Index, Dim_Index);
   begin
      for V of R.all loop
         V := 0.0;
      end loop;
      return R;
   end Zero_Hidden_Dim;

   function Zero_Dim_Hidden return E.Dim_Hidden_Ref is
      R : constant E.Dim_Hidden_Ref :=
        new Dim_Hidden_Matrix (Dim_Index, Hidden_Index);
   begin
      for V of R.all loop
         V := 0.0;
      end loop;
      return R;
   end Zero_Dim_Hidden;

   function Zero_Vocab_Dim return E.Vocab_Dim_Ref is
      R : constant E.Vocab_Dim_Ref :=
        new Vocab_Dim_Matrix (Vocab_Index, Dim_Index);
   begin
      for V of R.all loop
         V := 0.0;
      end loop;
      return R;
   end Zero_Vocab_Dim;

   procedure Allocate_Gradients (W : E.Weights; G : out E.Weights) is
      use type E.Vocab_Dim_Ref;
   begin
      G.Token_Embedding := Zero_Vocab_Dim;
      G.Layers := new E.Layer_Array;
      for LG of G.Layers.all loop
         LG.RMS_Att := Zero_Dim;
         LG.RMS_FFN := Zero_Dim;
         LG.Wq := Zero_Dim_Dim;
         LG.Wk := Zero_KV_Dim;
         LG.Wv := Zero_KV_Dim;
         LG.Wo := Zero_Dim_Dim;
         LG.W1 := Zero_Hidden_Dim;
         LG.W2 := Zero_Dim_Hidden;
         LG.W3 := Zero_Hidden_Dim;
      end loop;
      G.RMS_Final := Zero_Dim;
      G.Classifier :=
        (if W.Classifier = W.Token_Embedding then G.Token_Embedding
         else Zero_Vocab_Dim);
   end Allocate_Gradients;

   procedure Allocate (B : out Backward_State) is
   begin
      B.DX := Zero_Dim_Rows;
      B.DX_Mid := Zero_Dim_Rows;
      B.DQ := Zero_Dim_Rows;
      B.DKeys := Zero_Cache;
      B.DValues := Zero_Cache;
      B.DAtt := Zero_Att;
      B.DLogits := Zero_Vocab;
      B.D1 := Zero_Dim;
      B.D2 := Zero_Dim;
      B.DK := Zero_KV;
      B.DV := Zero_KV;
      B.DH := Zero_Hidden;
      B.DHb := Zero_Hidden;
      B.DHb2 := Zero_Hidden;
   end Allocate;

   --  Forward's statements in reverse, each through its backward kernel.
   --  Gradients flowing into one activation from two places add up: the
   --  residual stream's (its own and its branch's), xb's (from q, k and v,
   --  or from W1 and W3), a cached key's or value's (from every position
   --  that attends to it).
   procedure Backward
     (W       : E.Weights;
      A       : Activations;
      Tokens  : Token_Sequence;
      Targets : Token_Sequence;
      G       : E.Weights;
      B       : in out Backward_State)
   is
      N  : constant Positive := Targets'Length;
      DX : Dim_Rows renames B.DX.all;
      DM : Dim_Rows renames B.DX_Mid.all;
      D1 : Dim_Vector renames B.D1.all;
      D2 : Dim_Vector renames B.D2.all;
   begin
      --  The loss, the classifier and the final rmsnorm, at each position:
      --  DX becomes the gradient with respect to the last layer's output.
      for T in Targets'Range loop
         Cross_Entropy_Backward (B.DLogits.all, A.Logits (T), Targets (T), N);
         Matmul_Backward_Weights
           (G.Classifier.all, B.DLogits.all, A.X_Norm (T));
         Matmul_Backward_Input (D1, B.DLogits.all, W.Classifier.all);
         RMS_Norm_Backward
           (DX (T), G.RMS_Final.all, D1, A.X_Out (T), W.RMS_Final.all);
      end loop;

      for L in reverse Layer_Index loop
         declare
            LW : E.Layer_Weights renames W.Layers (L);
            LG : E.Layer_Weights renames G.Layers (L);
            LA : Layer_Activations renames A.Layers (L);
         begin
            --  FFN block, x_next = x_mid + W2 (swiglu (W1 xb, W3 xb)), xb
            --  = rmsnorm (x_mid): DM becomes the gradient with respect to
            --  x_mid, the residual's plus the branch's.
            for T in Targets'Range loop
               Matmul_Backward_Weights (LG.W2.all, DX (T), LA.H (T));
               Matmul_Backward_Input (B.DH.all, DX (T), LW.W2.all);
               SwiGLU_Backward
                 (B.DHb.all, B.DHb2.all, B.DH.all, LA.Hb (T), LA.Hb2 (T));
               Matmul_Backward_Weights (LG.W1.all, B.DHb.all, LA.Xb_FFN (T));
               Matmul_Backward_Weights (LG.W3.all, B.DHb2.all, LA.Xb_FFN (T));
               Matmul_Backward_Input (D1, B.DHb.all, LW.W1.all);
               Matmul_Backward_Input (D2, B.DHb2.all, LW.W3.all);
               for J in Dim_Index loop
                  D1 (J) := D1 (J) + D2 (J);
               end loop;
               RMS_Norm_Backward
                 (D2, LG.RMS_FFN.all, D1, LA.X_Mid (T), LW.RMS_FFN.all);
               for J in Dim_Index loop
                  DM (T) (J) := DX (T) (J) + D2 (J);
               end loop;
            end loop;

            --  Attention block, x_mid = x + Wo (attention (q, keys,
            --  values)): every position's query gradient, and the keys'
            --  and values' gradients summed over the positions that read
            --  them, which are complete only after the last.
            for V of B.DKeys.all loop
               V := 0.0;
            end loop;
            for V of B.DValues.all loop
               V := 0.0;
            end loop;
            for T in Targets'Range loop
               Matmul_Backward_Weights (LG.Wo.all, DM (T), LA.Xb_Out (T));
               Matmul_Backward_Input (D1, DM (T), LW.Wo.all);
               Attention_Backward
                 (B.DQ (T), B.DKeys.all, B.DValues.all, B.DAtt.all, D1,
                  LA.Att (T), LA.Q (T), LA.Keys.all, LA.Values.all,
                  Natural (T), Head_Size);
            end loop;

            --  Then, at each position, back through RoPE, the q, k and v
            --  projections and the attention rmsnorm: DX becomes the
            --  gradient with respect to the layer's input x.
            for T in Targets'Range loop
               for J in KV_Index loop
                  B.DK (J) := B.DKeys (T, J);
                  B.DV (J) := B.DValues (T, J);
               end loop;
               Rope_Backward (B.DQ (T), B.DK.all, Natural (T), Head_Size);
               Matmul_Backward_Weights (LG.Wq.all, B.DQ (T), LA.Xb_Att (T));
               Matmul_Backward_Weights (LG.Wk.all, B.DK.all, LA.Xb_Att (T));
               Matmul_Backward_Weights (LG.Wv.all, B.DV.all, LA.Xb_Att (T));
               Matmul_Backward_Input (D1, B.DQ (T), LW.Wq.all);
               Matmul_Backward_Input (D2, B.DK.all, LW.Wk.all);
               for J in Dim_Index loop
                  D1 (J) := D1 (J) + D2 (J);
               end loop;
               Matmul_Backward_Input (D2, B.DV.all, LW.Wv.all);
               for J in Dim_Index loop
                  D1 (J) := D1 (J) + D2 (J);
               end loop;
               RMS_Norm_Backward
                 (D2, LG.RMS_Att.all, D1, LA.X (T), LW.RMS_Att.all);
               for J in Dim_Index loop
                  DX (T) (J) := DM (T) (J) + D2 (J);
               end loop;
            end loop;
         end;
      end loop;

      --  Each token's embedding row started its residual stream.
      for T in Tokens'Range loop
         for J in Dim_Index loop
            G.Token_Embedding (Tokens (T), J) :=
              G.Token_Embedding (Tokens (T), J) + DX (T) (J);
         end loop;
      end loop;
   end Backward;

end Llamada.Training;
