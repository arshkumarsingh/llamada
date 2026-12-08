with Llamada.Math;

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
      A.K_Rows := new KV_Rows (Position);
      A.V_Rows := new KV_Rows (Position);
      for Row of A.K_Rows.all loop
         for V of Row loop
            V := 0.0;
         end loop;
      end loop;
      A.V_Rows.all := A.K_Rows.all;
      A.Xb_Rows := Zero_Dim_Rows;
   end Allocate;

   procedure Upload (W : E.Weights; D : out Device_Weights) is
   begin
      for L in Layer_Index loop
         declare
            LW : E.Layer_Weights renames W.Layers (L);
            LD : Device_Layer renames D.Layers (L);
         begin
            Upload (LD.Wq, LW.Wq.all'Address, LW.Wq'Length (1),
                    LW.Wq'Length (2));
            Upload (LD.Wk, LW.Wk.all'Address, LW.Wk'Length (1),
                    LW.Wk'Length (2));
            Upload (LD.Wv, LW.Wv.all'Address, LW.Wv'Length (1),
                    LW.Wv'Length (2));
            Upload (LD.Wo, LW.Wo.all'Address, LW.Wo'Length (1),
                    LW.Wo'Length (2));
            Upload (LD.W1, LW.W1.all'Address, LW.W1'Length (1),
                    LW.W1'Length (2));
            Upload (LD.W2, LW.W2.all'Address, LW.W2'Length (1),
                    LW.W2'Length (2));
            Upload (LD.W3, LW.W3.all'Address, LW.W3'Length (1),
                    LW.W3'Length (2));
         end;
      end loop;
      Upload (D.Classifier, W.Classifier.all'Address,
              W.Classifier'Length (1), W.Classifier'Length (2));
   end Upload;

   --  Out_Rows (T) := W * In_Rows (T) for every position T of In_Rows: on
   --  the CPU, Kernel a position at a time; on the GPU, with Device (W's
   --  copy there), one launch.  Every output element is the same sum in
   --  the same order either way.  One instance a weight shape, so a call
   --  with rows and weights that don't go together doesn't compile.
   generic
      type Out_Vector is private;
      type In_Vector is private;
      type Out_Rows is array (Position range <>) of Out_Vector;
      type In_Rows is array (Position range <>) of In_Vector;
      type Weights (<>) is private;
      type Device is new GPU.Device_Matrix;
      with procedure Kernel
        (Xout : out Out_Vector; X : In_Vector; W : Weights);
   procedure Rows_Matmul
     (Xout     : out Out_Rows;
      X        : In_Rows;
      W        : Weights;
      W_Device : Device;
      On_GPU   : Boolean;
      Space    : GPU.Workspace)
     with Pre => Xout'First = X'First and then Xout'Last = X'Last
                 and then X'Length > 0;

   procedure Rows_Matmul
     (Xout     : out Out_Rows;
      X        : In_Rows;
      W        : Weights;
      W_Device : Device;
      On_GPU   : Boolean;
      Space    : GPU.Workspace) is
   begin
      if On_GPU then
         GPU.Matmul_Rows
           (Xout (Xout'First)'Address, X (X'First)'Address,
            GPU.Device_Matrix (W_Device), X'Length, Space);
      else
         for T in X'Range loop
            Kernel (Xout (T), X (T), W);
         end loop;
      end if;
   end Rows_Matmul;

   procedure Matmul_Dim_Dim (Xout : out Dim_Vector; X : Dim_Vector;
                             W : Dim_Dim_Matrix);
   procedure Matmul_KV_Dim (Xout : out KV_Vector; X : Dim_Vector;
                            W : KV_Dim_Matrix);
   procedure Matmul_Hidden_Dim (Xout : out Hidden_Vector; X : Dim_Vector;
                                W : Hidden_Dim_Matrix);
   procedure Matmul_Dim_Hidden (Xout : out Dim_Vector; X : Hidden_Vector;
                                W : Dim_Hidden_Matrix);
   procedure Matmul_Vocab_Dim (Xout : out Vocab_Vector; X : Dim_Vector;
                               W : Vocab_Dim_Matrix);

   procedure Matmul_Dim_Dim (Xout : out Dim_Vector; X : Dim_Vector;
                             W : Dim_Dim_Matrix) is
   begin
      Matmul (Xout, X, W);
   end Matmul_Dim_Dim;

   procedure Matmul_KV_Dim (Xout : out KV_Vector; X : Dim_Vector;
                            W : KV_Dim_Matrix) is
   begin
      Matmul (Xout, X, W);
   end Matmul_KV_Dim;

   procedure Matmul_Hidden_Dim (Xout : out Hidden_Vector; X : Dim_Vector;
                                W : Hidden_Dim_Matrix) is
   begin
      Matmul (Xout, X, W);
   end Matmul_Hidden_Dim;

   procedure Matmul_Dim_Hidden (Xout : out Dim_Vector; X : Hidden_Vector;
                                W : Dim_Hidden_Matrix) is
   begin
      Matmul (Xout, X, W);
   end Matmul_Dim_Hidden;

   procedure Matmul_Vocab_Dim (Xout : out Vocab_Vector; X : Dim_Vector;
                               W : Vocab_Dim_Matrix) is
   begin
      Matmul (Xout, X, W);
   end Matmul_Vocab_Dim;

   --  The five shapes' batched matmuls, all called Matmul_Rows.
   procedure Matmul_Rows is new Rows_Matmul
     (Dim_Vector, Dim_Vector, Dim_Rows, Dim_Rows, Dim_Dim_Matrix,
      Dim_Dim_Device, Matmul_Dim_Dim);                 --  Wq, Wo
   procedure Matmul_Rows is new Rows_Matmul
     (KV_Vector, Dim_Vector, KV_Rows, Dim_Rows, KV_Dim_Matrix,
      KV_Dim_Device, Matmul_KV_Dim);                   --  Wk, Wv
   procedure Matmul_Rows is new Rows_Matmul
     (Hidden_Vector, Dim_Vector, Hidden_Rows, Dim_Rows, Hidden_Dim_Matrix,
      Hidden_Dim_Device, Matmul_Hidden_Dim);           --  W1, W3
   procedure Matmul_Rows is new Rows_Matmul
     (Dim_Vector, Hidden_Vector, Dim_Rows, Hidden_Rows, Dim_Hidden_Matrix,
      Dim_Hidden_Device, Matmul_Dim_Hidden);           --  W2
   procedure Matmul_Rows is new Rows_Matmul
     (Vocab_Vector, Dim_Vector, Vocab_Rows, Dim_Rows, Vocab_Dim_Matrix,
      Vocab_Dim_Device, Matmul_Vocab_Dim);             --  the classifier

   procedure Forward
     (W      : E.Weights;
      A      : in out Activations;
      Tokens : Token_Sequence;
      On     : access constant Device_Weights := null)
   is
      --  When On is null, the CPU's; its matrices are then never read.
      No_Device : aliased constant Device_Weights := (others => <>);
      Dev_Of    : constant access constant Device_Weights :=
        (if On = null then No_Device'Access else On);
      Dev       : Device_Weights renames Dev_Of.all;
      On_GPU    : constant Boolean := On /= null;
      R         : constant Token_Sequence := Tokens;  --  for its range
      X0        : Dim_Rows renames A.Layers (Layer_Index'First).X.all;
      Xb        : Dim_Rows renames A.Xb_Rows.all;
      K_Rows    : KV_Rows renames A.K_Rows.all;
      V_Rows    : KV_Rows renames A.V_Rows.all;
   begin
      if On_GPU and then not GPU.Is_Created (A.Device) then
         GPU.Create (A.Device);
      end if;
      --  Each token's embedding row starts its residual stream.
      for T in Tokens'Range loop
         for J in Dim_Index loop
            X0 (T) (J) := W.Token_Embedding (Tokens (T), J);
         end loop;
      end loop;

      for L in Layer_Index loop
         declare
            LW     : E.Layer_Weights renames W.Layers (L);
            LD     : Device_Layer renames Dev.Layers (L);
            LA     : Layer_Activations renames A.Layers (L);
            Keys   : Cache_Matrix renames LA.Keys.all;
            Values : Cache_Matrix renames LA.Values.all;
            --  This layer's output is the next layer's input.
            X_Next : constant Dim_Rows_Ref :=
              (if L = Layer_Index'Last then A.X_Out
               else A.Layers (L + 1).X);
         begin
            --  Engine.Forward's statements for this layer, each for every
            --  position before the next: a position's values depend only
            --  on its own row, but for attention, which needs this layer's
            --  rows 0 .. T, all of them cached first.

            --  Attention block: norm, project to q, k, v, rotate q and k,
            --  cache k and v, then attend over rows 0 .. T.
            for T in R'Range loop
               RMS_Norm (LA.Xb_Att (T), LA.X (T), LW.RMS_Att.all);
            end loop;
            Matmul_Rows
              (LA.Q (R'Range), LA.Xb_Att (R'Range), LW.Wq.all, LD.Wq, On_GPU,
               A.Device);
            Matmul_Rows
              (K_Rows (R'Range), LA.Xb_Att (R'Range), LW.Wk.all, LD.Wk,
               On_GPU, A.Device);
            Matmul_Rows
              (V_Rows (R'Range), LA.Xb_Att (R'Range), LW.Wv.all, LD.Wv,
               On_GPU, A.Device);
            for T in R'Range loop
               Rope (LA.Q (T), K_Rows (T), Natural (T), Head_Size);
               for J in KV_Index loop
                  Keys (T, J) := K_Rows (T) (J);
                  Values (T, J) := V_Rows (T) (J);
               end loop;
            end loop;
            for T in R'Range loop
               Attention
                 (LA.Xb_Out (T), LA.Att (T), LA.Q (T), Keys, Values,
                  Natural (T), Head_Size);
            end loop;
            Matmul_Rows
              (Xb (R'Range), LA.Xb_Out (R'Range), LW.Wo.all, LD.Wo, On_GPU,
               A.Device);
            for T in R'Range loop
               for J in Dim_Index loop
                  LA.X_Mid (T) (J) := LA.X (T) (J) + Xb (T) (J);
               end loop;
            end loop;

            --  FFN block: norm, gate and up projections, SwiGLU (on a
            --  copy, so the gate before it stays), down.
            for T in R'Range loop
               RMS_Norm (LA.Xb_FFN (T), LA.X_Mid (T), LW.RMS_FFN.all);
            end loop;
            Matmul_Rows
              (LA.Hb (R'Range), LA.Xb_FFN (R'Range), LW.W1.all, LD.W1,
               On_GPU, A.Device);
            Matmul_Rows
              (LA.Hb2 (R'Range), LA.Xb_FFN (R'Range), LW.W3.all, LD.W3,
               On_GPU, A.Device);
            for T in R'Range loop
               LA.H (T) := LA.Hb (T);
               SwiGLU (LA.H (T), LA.Hb2 (T));
            end loop;
            Matmul_Rows
              (Xb (R'Range), LA.H (R'Range), LW.W2.all, LD.W2, On_GPU,
               A.Device);
            for T in R'Range loop
               for J in Dim_Index loop
                  X_Next (T) (J) := LA.X_Mid (T) (J) + Xb (T) (J);
               end loop;
            end loop;
         end;
      end loop;

      for T in R'Range loop
         RMS_Norm (A.X_Norm (T), A.X_Out (T), W.RMS_Final.all);
      end loop;
      Matmul_Rows
        (A.Logits (R'Range), A.X_Norm (R'Range), W.Classifier.all,
         Dev.Classifier, On_GPU, A.Device);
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
      B.DLogits := Zero_Vocab_Rows;
      B.D1 := Zero_Dim_Rows;
      B.D2 := Zero_Dim_Rows;
      B.D3 := Zero_Dim_Rows;
      B.DK := new KV_Rows (Position);
      B.DV := new KV_Rows (Position);
      for Row of B.DK.all loop
         for V of Row loop
            V := 0.0;
         end loop;
      end loop;
      B.DV.all := B.DK.all;
      B.DH := Zero_Hidden_Rows;
      B.DHb := Zero_Hidden_Rows;
      B.DHb2 := Zero_Hidden_Rows;
   end Allocate;

   --  Backward's batched matmuls, as Rows_Matmul is Forward's.
   --  Rows_Input: DX (T) := W' * DY (T) for every position T, on the CPU
   --  (Kernel a position at a time) or the GPU, the same bits.
   generic
      type DX_Vector is private;
      type DY_Vector is private;
      type DX_Rows is array (Position range <>) of DX_Vector;
      type DY_Rows is array (Position range <>) of DY_Vector;
      type Weights (<>) is private;
      type Device is new GPU.Device_Matrix;
      with procedure Kernel
        (DX : out DX_Vector; DY : DY_Vector; W : Weights);
   procedure Rows_Input
     (DX       : out DX_Rows;
      DY       : DY_Rows;
      W        : Weights;
      W_Device : Device;
      On_GPU   : Boolean;
      Space    : GPU.Workspace)
     with Pre => DX'First = DY'First and then DX'Last = DY'Last
                 and then DY'Length > 0;

   procedure Rows_Input
     (DX       : out DX_Rows;
      DY       : DY_Rows;
      W        : Weights;
      W_Device : Device;
      On_GPU   : Boolean;
      Space    : GPU.Workspace) is
   begin
      if On_GPU then
         GPU.Matmul_Backward_Input_Rows
           (DX (DX'First)'Address, DY (DY'First)'Address,
            GPU.Device_Matrix (W_Device), DY'Length, Space);
      else
         for T in DY'Range loop
            Kernel (DX (T), DY (T), W);
         end loop;
      end if;
   end Rows_Input;

   --  Rows_Weights: DW += DY (T) * X (T)' for T in order, into DW on the
   --  CPU or into DW_Device on the GPU, the same bits.
   generic
      type DY_Vector is private;
      type X_Vector is private;
      type DY_Rows is array (Position range <>) of DY_Vector;
      type X_Rows is array (Position range <>) of X_Vector;
      type Weights (<>) is private;
      type Device is new GPU.Device_Matrix;
      with procedure Kernel
        (DW : in out Weights; DY : DY_Vector; X : X_Vector);
   procedure Rows_Weights
     (DW        : in out Weights;
      DW_Device : Device;
      DY        : DY_Rows;
      X         : X_Rows;
      On_GPU    : Boolean;
      Space     : GPU.Workspace)
     with Pre => DY'First = X'First and then DY'Last = X'Last
                 and then DY'Length > 0;

   procedure Rows_Weights
     (DW        : in out Weights;
      DW_Device : Device;
      DY        : DY_Rows;
      X         : X_Rows;
      On_GPU    : Boolean;
      Space     : GPU.Workspace) is
   begin
      if On_GPU then
         GPU.Matmul_Backward_Weights_Rows
           (GPU.Device_Matrix (DW_Device), DY (DY'First)'Address,
            X (X'First)'Address, DY'Length, Space);
      else
         for T in DY'Range loop
            Kernel (DW, DY (T), X (T));
         end loop;
      end if;
   end Rows_Weights;

   --  The typed kernels under the generics' names, a shape each.
   procedure Input_Dim_Dim (DX : out Dim_Vector; DY : Dim_Vector;
                            W : Dim_Dim_Matrix);
   procedure Input_KV_Dim (DX : out Dim_Vector; DY : KV_Vector;
                           W : KV_Dim_Matrix);
   procedure Input_Hidden_Dim (DX : out Dim_Vector; DY : Hidden_Vector;
                               W : Hidden_Dim_Matrix);
   procedure Input_Dim_Hidden (DX : out Hidden_Vector; DY : Dim_Vector;
                               W : Dim_Hidden_Matrix);
   procedure Input_Vocab_Dim (DX : out Dim_Vector; DY : Vocab_Vector;
                              W : Vocab_Dim_Matrix);
   procedure Input_Dim_Dim (DX : out Dim_Vector; DY : Dim_Vector;
                            W : Dim_Dim_Matrix) is
   begin
      Matmul_Backward_Input (DX, DY, W);
   end Input_Dim_Dim;
   procedure Input_KV_Dim (DX : out Dim_Vector; DY : KV_Vector;
                           W : KV_Dim_Matrix) is
   begin
      Matmul_Backward_Input (DX, DY, W);
   end Input_KV_Dim;
   procedure Input_Hidden_Dim (DX : out Dim_Vector; DY : Hidden_Vector;
                               W : Hidden_Dim_Matrix) is
   begin
      Matmul_Backward_Input (DX, DY, W);
   end Input_Hidden_Dim;
   procedure Input_Dim_Hidden (DX : out Hidden_Vector; DY : Dim_Vector;
                               W : Dim_Hidden_Matrix) is
   begin
      Matmul_Backward_Input (DX, DY, W);
   end Input_Dim_Hidden;
   procedure Input_Vocab_Dim (DX : out Dim_Vector; DY : Vocab_Vector;
                              W : Vocab_Dim_Matrix) is
   begin
      Matmul_Backward_Input (DX, DY, W);
   end Input_Vocab_Dim;

   procedure Weights_Dim_Dim (DW : in out Dim_Dim_Matrix; DY : Dim_Vector;
                              X : Dim_Vector);
   procedure Weights_KV_Dim (DW : in out KV_Dim_Matrix; DY : KV_Vector;
                             X : Dim_Vector);
   procedure Weights_Hidden_Dim (DW : in out Hidden_Dim_Matrix;
                                 DY : Hidden_Vector; X : Dim_Vector);
   procedure Weights_Dim_Hidden (DW : in out Dim_Hidden_Matrix;
                                 DY : Dim_Vector; X : Hidden_Vector);
   procedure Weights_Vocab_Dim (DW : in out Vocab_Dim_Matrix;
                                DY : Vocab_Vector; X : Dim_Vector);
   procedure Weights_Dim_Dim (DW : in out Dim_Dim_Matrix; DY : Dim_Vector;
                              X : Dim_Vector) is
   begin
      Matmul_Backward_Weights (DW, DY, X);
   end Weights_Dim_Dim;
   procedure Weights_KV_Dim (DW : in out KV_Dim_Matrix; DY : KV_Vector;
                             X : Dim_Vector) is
   begin
      Matmul_Backward_Weights (DW, DY, X);
   end Weights_KV_Dim;
   procedure Weights_Hidden_Dim (DW : in out Hidden_Dim_Matrix;
                                 DY : Hidden_Vector; X : Dim_Vector) is
   begin
      Matmul_Backward_Weights (DW, DY, X);
   end Weights_Hidden_Dim;
   procedure Weights_Dim_Hidden (DW : in out Dim_Hidden_Matrix;
                                 DY : Dim_Vector; X : Hidden_Vector) is
   begin
      Matmul_Backward_Weights (DW, DY, X);
   end Weights_Dim_Hidden;
   procedure Weights_Vocab_Dim (DW : in out Vocab_Dim_Matrix;
                                DY : Vocab_Vector; X : Dim_Vector) is
   begin
      Matmul_Backward_Weights (DW, DY, X);
   end Weights_Vocab_Dim;

   --  The five shapes', all called Backward_Input_Rows and
   --  Backward_Weights_Rows.
   procedure Backward_Input_Rows is new Rows_Input
     (Dim_Vector, Dim_Vector, Dim_Rows, Dim_Rows, Dim_Dim_Matrix,
      Dim_Dim_Device, Input_Dim_Dim);                   --  Wq, Wo
   procedure Backward_Input_Rows is new Rows_Input
     (Dim_Vector, KV_Vector, Dim_Rows, KV_Rows, KV_Dim_Matrix,
      KV_Dim_Device, Input_KV_Dim);                     --  Wk, Wv
   procedure Backward_Input_Rows is new Rows_Input
     (Dim_Vector, Hidden_Vector, Dim_Rows, Hidden_Rows, Hidden_Dim_Matrix,
      Hidden_Dim_Device, Input_Hidden_Dim);             --  W1, W3
   procedure Backward_Input_Rows is new Rows_Input
     (Hidden_Vector, Dim_Vector, Hidden_Rows, Dim_Rows, Dim_Hidden_Matrix,
      Dim_Hidden_Device, Input_Dim_Hidden);             --  W2
   procedure Backward_Input_Rows is new Rows_Input
     (Dim_Vector, Vocab_Vector, Dim_Rows, Vocab_Rows, Vocab_Dim_Matrix,
      Vocab_Dim_Device, Input_Vocab_Dim);               --  the classifier

   procedure Backward_Weights_Rows is new Rows_Weights
     (Dim_Vector, Dim_Vector, Dim_Rows, Dim_Rows, Dim_Dim_Matrix,
      Dim_Dim_Device, Weights_Dim_Dim);                 --  Wq, Wo
   procedure Backward_Weights_Rows is new Rows_Weights
     (KV_Vector, Dim_Vector, KV_Rows, Dim_Rows, KV_Dim_Matrix,
      KV_Dim_Device, Weights_KV_Dim);                   --  Wk, Wv
   procedure Backward_Weights_Rows is new Rows_Weights
     (Hidden_Vector, Dim_Vector, Hidden_Rows, Dim_Rows, Hidden_Dim_Matrix,
      Hidden_Dim_Device, Weights_Hidden_Dim);           --  W1, W3
   procedure Backward_Weights_Rows is new Rows_Weights
     (Dim_Vector, Hidden_Vector, Dim_Rows, Hidden_Rows, Dim_Hidden_Matrix,
      Dim_Hidden_Device, Weights_Dim_Hidden);           --  W2
   procedure Backward_Weights_Rows is new Rows_Weights
     (Vocab_Vector, Dim_Vector, Vocab_Rows, Dim_Rows, Vocab_Dim_Matrix,
      Vocab_Dim_Device, Weights_Vocab_Dim);             --  the classifier

   --  Forward's statements in reverse, each through its backward kernel,
   --  each step for every position before the next (as in Forward: a
   --  position's values depend on its own rows, and what several add
   --  into, a weight's gradient or a cached key's, they add in position
   --  order either way).  Gradients flowing into one activation from two
   --  places add up: the residual stream's (its own and its branch's),
   --  xb's (from q, k and v, or from W1 and W3), a cached key's or
   --  value's (from every position that attends to it).
   procedure Backward
     (W       : E.Weights;
      A       : Activations;
      Tokens  : Token_Sequence;
      Targets : Token_Sequence;
      G       : E.Weights;
      B       : in out Backward_State;
      Count   : Natural := 0;
      On      : access constant Device_Weights := null;
      DG      : access constant Device_Gradients := null)
   is
      N  : constant Positive :=
        (if Count = 0 then Targets'Length else Count);
      R  : constant Token_Sequence := Targets;  --  for its range
      --  When On is null, the CPU's; the device matrices are never read.
      No_Weights   : aliased constant Device_Weights := (others => <>);
      No_Gradients : aliased constant Device_Gradients := (others => <>);
      Dev_Of  : constant access constant Device_Weights :=
        (if On = null then No_Weights'Access else On);
      Grad_Of : constant access constant Device_Gradients :=
        (if DG = null then No_Gradients'Access else DG);
      Dev     : Device_Weights renames Dev_Of.all;
      DGrad   : Device_Gradients renames Grad_Of.all;
      On_GPU  : constant Boolean := On /= null;
      Space   : GPU.Workspace renames A.Device;
      DX : Dim_Rows renames B.DX.all;
      DM : Dim_Rows renames B.DX_Mid.all;
      D1 : Dim_Rows renames B.D1.all;
      D2 : Dim_Rows renames B.D2.all;
      D3 : Dim_Rows renames B.D3.all;
   begin
      --  The loss, the classifier and the final rmsnorm: DX becomes the
      --  gradient with respect to the last layer's output.
      for T in R'Range loop
         Cross_Entropy_Backward
           (B.DLogits (T), A.Logits (T), Targets (T), N);
      end loop;
      Backward_Weights_Rows
        (G.Classifier.all, DGrad.Classifier, B.DLogits (R'Range),
         A.X_Norm (R'Range), On_GPU, Space);
      Backward_Input_Rows
        (D1 (R'Range), B.DLogits (R'Range), W.Classifier.all,
         Dev.Classifier, On_GPU, Space);
      for T in R'Range loop
         RMS_Norm_Backward
           (DX (T), G.RMS_Final.all, D1 (T), A.X_Out (T), W.RMS_Final.all);
      end loop;

      for L in reverse Layer_Index loop
         declare
            LW  : E.Layer_Weights renames W.Layers (L);
            LG  : E.Layer_Weights renames G.Layers (L);
            LD  : Device_Layer renames Dev.Layers (L);
            LDG : Device_Layer renames DGrad.Layers (L);
            LA  : Layer_Activations renames A.Layers (L);
         begin
            --  FFN block, x_next = x_mid + W2 (swiglu (W1 xb, W3 xb)), xb
            --  = rmsnorm (x_mid): DM becomes the gradient with respect to
            --  x_mid, the residual's plus the branch's.
            Backward_Weights_Rows
              (LG.W2.all, LDG.W2, DX (R'Range), LA.H (R'Range), On_GPU,
               Space);
            Backward_Input_Rows
              (B.DH (R'Range), DX (R'Range), LW.W2.all, LD.W2, On_GPU,
               Space);
            for T in R'Range loop
               SwiGLU_Backward
                 (B.DHb (T), B.DHb2 (T), B.DH (T), LA.Hb (T), LA.Hb2 (T));
            end loop;
            Backward_Weights_Rows
              (LG.W1.all, LDG.W1, B.DHb (R'Range), LA.Xb_FFN (R'Range),
               On_GPU, Space);
            Backward_Weights_Rows
              (LG.W3.all, LDG.W3, B.DHb2 (R'Range), LA.Xb_FFN (R'Range),
               On_GPU, Space);
            Backward_Input_Rows
              (D1 (R'Range), B.DHb (R'Range), LW.W1.all, LD.W1, On_GPU,
               Space);
            Backward_Input_Rows
              (D2 (R'Range), B.DHb2 (R'Range), LW.W3.all, LD.W3, On_GPU,
               Space);
            for T in R'Range loop
               for J in Dim_Index loop
                  D1 (T) (J) := D1 (T) (J) + D2 (T) (J);
               end loop;
               RMS_Norm_Backward
                 (D2 (T), LG.RMS_FFN.all, D1 (T), LA.X_Mid (T),
                  LW.RMS_FFN.all);
               for J in Dim_Index loop
                  DM (T) (J) := DX (T) (J) + D2 (T) (J);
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
            Backward_Weights_Rows
              (LG.Wo.all, LDG.Wo, DM (R'Range), LA.Xb_Out (R'Range), On_GPU,
               Space);
            Backward_Input_Rows
              (D1 (R'Range), DM (R'Range), LW.Wo.all, LD.Wo, On_GPU, Space);
            for T in R'Range loop
               Attention_Backward
                 (B.DQ (T), B.DKeys.all, B.DValues.all, B.DAtt.all, D1 (T),
                  LA.Att (T), LA.Q (T), LA.Keys.all, LA.Values.all,
                  Natural (T), Head_Size);
            end loop;

            --  Then back through RoPE, the q, k and v projections and the
            --  attention rmsnorm: DX becomes the gradient with respect to
            --  the layer's input x.
            for T in R'Range loop
               for J in KV_Index loop
                  B.DK (T) (J) := B.DKeys (T, J);
                  B.DV (T) (J) := B.DValues (T, J);
               end loop;
               Rope_Backward (B.DQ (T), B.DK (T), Natural (T), Head_Size);
            end loop;
            Backward_Weights_Rows
              (LG.Wq.all, LDG.Wq, B.DQ (R'Range), LA.Xb_Att (R'Range),
               On_GPU, Space);
            Backward_Weights_Rows
              (LG.Wk.all, LDG.Wk, B.DK (R'Range), LA.Xb_Att (R'Range),
               On_GPU, Space);
            Backward_Weights_Rows
              (LG.Wv.all, LDG.Wv, B.DV (R'Range), LA.Xb_Att (R'Range),
               On_GPU, Space);
            Backward_Input_Rows
              (D1 (R'Range), B.DQ (R'Range), LW.Wq.all, LD.Wq, On_GPU,
               Space);
            Backward_Input_Rows
              (D2 (R'Range), B.DK (R'Range), LW.Wk.all, LD.Wk, On_GPU,
               Space);
            Backward_Input_Rows
              (D3 (R'Range), B.DV (R'Range), LW.Wv.all, LD.Wv, On_GPU,
               Space);
            for T in R'Range loop
               for J in Dim_Index loop
                  D1 (T) (J) := D1 (T) (J) + D2 (T) (J);
               end loop;
               for J in Dim_Index loop
                  D1 (T) (J) := D1 (T) (J) + D3 (T) (J);
               end loop;
               RMS_Norm_Backward
                 (D2 (T), LG.RMS_Att.all, D1 (T), LA.X (T), LW.RMS_Att.all);
               for J in Dim_Index loop
                  DX (T) (J) := DM (T) (J) + D2 (T) (J);
               end loop;
            end loop;
         end;
      end loop;

      --  Each token's embedding row started its residual stream.
      if On_GPU then
         GPU.Embedding_Backward
           (GPU.Device_Matrix (DGrad.Embedding), Tokens (Tokens'First)'Address,
            DX (Tokens'First)'Address, Tokens'Length, Space);
      else
         for T in Tokens'Range loop
            for J in Dim_Index loop
               G.Token_Embedding (Tokens (T), J) :=
                 G.Token_Embedding (Tokens (T), J) + DX (T) (J);
            end loop;
         end loop;
      end if;
   end Backward;

   procedure Allocate (W : E.Weights; DG : out Device_Gradients) is
      --  A gradient on the device, all 0.0, the shape of its weight.
      generic
         type Weights (<>) is private;
         type Device is new GPU.Device_Matrix;
         with function Rows (M : Weights) return Positive;
         with function Cols (M : Weights) return Positive;
      procedure Generic_Zeros (D : out Device; M : Weights);
      procedure Generic_Zeros (D : out Device; M : Weights) is
      begin
         GPU.Allocate_Zero (GPU.Device_Matrix (D), Rows (M), Cols (M));
      end Generic_Zeros;

      function Rows (M : Dim_Dim_Matrix) return Positive is (M'Length (1));
      function Cols (M : Dim_Dim_Matrix) return Positive is (M'Length (2));
      function Rows (M : KV_Dim_Matrix) return Positive is (M'Length (1));
      function Cols (M : KV_Dim_Matrix) return Positive is (M'Length (2));
      function Rows (M : Hidden_Dim_Matrix) return Positive
      is (M'Length (1));
      function Cols (M : Hidden_Dim_Matrix) return Positive
      is (M'Length (2));
      function Rows (M : Dim_Hidden_Matrix) return Positive
      is (M'Length (1));
      function Cols (M : Dim_Hidden_Matrix) return Positive
      is (M'Length (2));
      function Rows (M : Vocab_Dim_Matrix) return Positive
      is (M'Length (1));
      function Cols (M : Vocab_Dim_Matrix) return Positive
      is (M'Length (2));

      procedure Zeros is new Generic_Zeros
        (Dim_Dim_Matrix, Dim_Dim_Device, Rows, Cols);
      procedure Zeros is new Generic_Zeros
        (KV_Dim_Matrix, KV_Dim_Device, Rows, Cols);
      procedure Zeros is new Generic_Zeros
        (Hidden_Dim_Matrix, Hidden_Dim_Device, Rows, Cols);
      procedure Zeros is new Generic_Zeros
        (Dim_Hidden_Matrix, Dim_Hidden_Device, Rows, Cols);
      procedure Zeros is new Generic_Zeros
        (Vocab_Dim_Matrix, Vocab_Dim_Device, Rows, Cols);
   begin
      for L in Layer_Index loop
         declare
            LW  : E.Layer_Weights renames W.Layers (L);
            LDG : Device_Layer renames DG.Layers (L);
         begin
            Zeros (LDG.Wq, LW.Wq.all);
            Zeros (LDG.Wk, LW.Wk.all);
            Zeros (LDG.Wv, LW.Wv.all);
            Zeros (LDG.Wo, LW.Wo.all);
            Zeros (LDG.W1, LW.W1.all);
            Zeros (LDG.W2, LW.W2.all);
            Zeros (LDG.W3, LW.W3.all);
         end;
      end loop;
      Zeros (DG.Embedding, W.Token_Embedding.all);
      if W.Classifier = W.Token_Embedding then
         DG.Classifier := DG.Embedding;
      else
         Zeros (DG.Classifier, W.Classifier.all);
      end if;
   end Allocate;

   --  Each matrix of DG once (the classifier, when tied, is the
   --  embedding).
   generic
      with procedure Each (M : GPU.Device_Matrix; Into : GPU.Device_Matrix);
   procedure For_Each_Matrix (DG, Into : Device_Gradients);

   procedure For_Each_Matrix (DG, Into : Device_Gradients) is
      use type GPU.Device_Matrix;
   begin
      for L in Layer_Index loop
         Each (GPU.Device_Matrix (DG.Layers (L).Wq),
               GPU.Device_Matrix (Into.Layers (L).Wq));
         Each (GPU.Device_Matrix (DG.Layers (L).Wk),
               GPU.Device_Matrix (Into.Layers (L).Wk));
         Each (GPU.Device_Matrix (DG.Layers (L).Wv),
               GPU.Device_Matrix (Into.Layers (L).Wv));
         Each (GPU.Device_Matrix (DG.Layers (L).Wo),
               GPU.Device_Matrix (Into.Layers (L).Wo));
         Each (GPU.Device_Matrix (DG.Layers (L).W1),
               GPU.Device_Matrix (Into.Layers (L).W1));
         Each (GPU.Device_Matrix (DG.Layers (L).W2),
               GPU.Device_Matrix (Into.Layers (L).W2));
         Each (GPU.Device_Matrix (DG.Layers (L).W3),
               GPU.Device_Matrix (Into.Layers (L).W3));
      end loop;
      Each (GPU.Device_Matrix (DG.Embedding),
            GPU.Device_Matrix (Into.Embedding));
      if GPU.Device_Matrix (DG.Classifier)
        /= GPU.Device_Matrix (DG.Embedding)
      then
         Each (GPU.Device_Matrix (DG.Classifier),
               GPU.Device_Matrix (Into.Classifier));
      end if;
   end For_Each_Matrix;

   procedure Zero (DG : Device_Gradients; Space : GPU.Workspace) is
      procedure Zero_One (M : GPU.Device_Matrix; Into : GPU.Device_Matrix) is
         pragma Unreferenced (Into);
      begin
         GPU.Zero (M, Space);
      end Zero_One;
      procedure Zero_All is new For_Each_Matrix (Zero_One);
   begin
      Zero_All (DG, DG);
   end Zero;

   procedure Add
     (Into : Device_Gradients; DG : Device_Gradients; Space : GPU.Workspace)
   is
      procedure Add_One (M : GPU.Device_Matrix; To : GPU.Device_Matrix) is
      begin
         GPU.Add (To, M, Space);
      end Add_One;
      procedure Add_All is new For_Each_Matrix (Add_One);
   begin
      Add_All (DG, Into);
   end Add;

   procedure Download
     (DG : Device_Gradients; G : E.Weights; Space : GPU.Workspace) is
   begin
      for L in Layer_Index loop
         declare
            LDG : Device_Layer renames DG.Layers (L);
            LG  : E.Layer_Weights renames G.Layers (L);
         begin
            GPU.Download
              (LG.Wq.all'Address, GPU.Device_Matrix (LDG.Wq), Space);
            GPU.Download
              (LG.Wk.all'Address, GPU.Device_Matrix (LDG.Wk), Space);
            GPU.Download
              (LG.Wv.all'Address, GPU.Device_Matrix (LDG.Wv), Space);
            GPU.Download
              (LG.Wo.all'Address, GPU.Device_Matrix (LDG.Wo), Space);
            GPU.Download
              (LG.W1.all'Address, GPU.Device_Matrix (LDG.W1), Space);
            GPU.Download
              (LG.W2.all'Address, GPU.Device_Matrix (LDG.W2), Space);
            GPU.Download
              (LG.W3.all'Address, GPU.Device_Matrix (LDG.W3), Space);
         end;
      end loop;
      GPU.Download (G.Token_Embedding.all'Address,
                    GPU.Device_Matrix (DG.Embedding), Space);
      if G.Classifier /= G.Token_Embedding then
         GPU.Download (G.Classifier.all'Address,
                       GPU.Device_Matrix (DG.Classifier), Space);
      end if;
   end Download;

   procedure Refresh (W : E.Weights; D : Device_Weights) is
   begin
      for L in Layer_Index loop
         declare
            LW : E.Layer_Weights renames W.Layers (L);
            LD : Device_Layer renames D.Layers (L);
         begin
            GPU.Refresh (GPU.Device_Matrix (LD.Wq), LW.Wq.all'Address);
            GPU.Refresh (GPU.Device_Matrix (LD.Wk), LW.Wk.all'Address);
            GPU.Refresh (GPU.Device_Matrix (LD.Wv), LW.Wv.all'Address);
            GPU.Refresh (GPU.Device_Matrix (LD.Wo), LW.Wo.all'Address);
            GPU.Refresh (GPU.Device_Matrix (LD.W1), LW.W1.all'Address);
            GPU.Refresh (GPU.Device_Matrix (LD.W2), LW.W2.all'Address);
            GPU.Refresh (GPU.Device_Matrix (LD.W3), LW.W3.all'Address);
         end;
      end loop;
      GPU.Refresh (GPU.Device_Matrix (D.Classifier), W.Classifier.all'Address);
   end Refresh;

   --  Zero_Gradients and Add_Gradients on one tensor.
   generic
      type Row is (<>);
      type Col is (<>);
      type Matrix is array (Row range <>, Col range <>) of Real;
   procedure Zero_Matrix (M : out Matrix);

   procedure Zero_Matrix (M : out Matrix) is
   begin
      for V of M loop
         V := 0.0;
      end loop;
   end Zero_Matrix;

   generic
      type Row is (<>);
      type Col is (<>);
      type Matrix is array (Row range <>, Col range <>) of Real;
   procedure Add_Matrix (Into : in out Matrix; M : Matrix);

   procedure Add_Matrix (Into : in out Matrix; M : Matrix) is
   begin
      for R in Into'Range (1) loop
         for C in Into'Range (2) loop
            Into (R, C) := Into (R, C) + M (R, C);
         end loop;
      end loop;
   end Add_Matrix;

   procedure Zero is new Zero_Matrix (Dim_Index, Dim_Index, Dim_Dim_Matrix);
   procedure Zero is new Zero_Matrix (KV_Index, Dim_Index, KV_Dim_Matrix);
   procedure Zero is new Zero_Matrix
     (Hidden_Index, Dim_Index, Hidden_Dim_Matrix);
   procedure Zero is new Zero_Matrix
     (Dim_Index, Hidden_Index, Dim_Hidden_Matrix);
   procedure Zero is new Zero_Matrix
     (Vocab_Index, Dim_Index, Vocab_Dim_Matrix);
   procedure Add is new Add_Matrix (Dim_Index, Dim_Index, Dim_Dim_Matrix);
   procedure Add is new Add_Matrix (KV_Index, Dim_Index, KV_Dim_Matrix);
   procedure Add is new Add_Matrix
     (Hidden_Index, Dim_Index, Hidden_Dim_Matrix);
   procedure Add is new Add_Matrix
     (Dim_Index, Hidden_Index, Dim_Hidden_Matrix);
   procedure Add is new Add_Matrix
     (Vocab_Index, Dim_Index, Vocab_Dim_Matrix);

   procedure Zero (V : out Dim_Array) is
   begin
      for X of V loop
         X := 0.0;
      end loop;
   end Zero;

   procedure Add (Into : in out Dim_Array; V : Dim_Array) is
   begin
      for J in Into'Range loop
         Into (J) := Into (J) + V (J);
      end loop;
   end Add;

   procedure Zero_Gradients (G : E.Weights) is
   begin
      Zero (G.Token_Embedding.all);
      for LG of G.Layers.all loop
         Zero (LG.RMS_Att.all);
         Zero (LG.Wq.all);
         Zero (LG.Wk.all);
         Zero (LG.Wv.all);
         Zero (LG.Wo.all);
         Zero (LG.RMS_FFN.all);
         Zero (LG.W1.all);
         Zero (LG.W2.all);
         Zero (LG.W3.all);
      end loop;
      Zero (G.RMS_Final.all);
      if G.Classifier /= G.Token_Embedding then
         Zero (G.Classifier.all);
      end if;
   end Zero_Gradients;

   procedure Add_Gradients (Into : E.Weights; G : E.Weights) is
   begin
      Add (Into.Token_Embedding.all, G.Token_Embedding.all);
      for L in Layer_Index loop
         declare
            LI : E.Layer_Weights renames Into.Layers (L);
            LG : E.Layer_Weights renames G.Layers (L);
         begin
            Add (LI.RMS_Att.all, LG.RMS_Att.all);
            Add (LI.Wq.all, LG.Wq.all);
            Add (LI.Wk.all, LG.Wk.all);
            Add (LI.Wv.all, LG.Wv.all);
            Add (LI.Wo.all, LG.Wo.all);
            Add (LI.RMS_FFN.all, LG.RMS_FFN.all);
            Add (LI.W1.all, LG.W1.all);
            Add (LI.W2.all, LG.W2.all);
            Add (LI.W3.all, LG.W3.all);
         end;
      end loop;
      Add (Into.RMS_Final.all, G.RMS_Final.all);
      if G.Classifier /= G.Token_Embedding then
         Add (Into.Classifier.all, G.Classifier.all);
      end if;
   end Add_Gradients;

   procedure Zero_Norms (G : E.Weights) is
   begin
      for LG of G.Layers.all loop
         Zero (LG.RMS_Att.all);
         Zero (LG.RMS_FFN.all);
      end loop;
      Zero (G.RMS_Final.all);
   end Zero_Norms;

   procedure Add_Norms (Into : E.Weights; G : E.Weights) is
   begin
      for L in Layer_Index loop
         Add (Into.Layers (L).RMS_Att.all, G.Layers (L).RMS_Att.all);
         Add (Into.Layers (L).RMS_FFN.all, G.Layers (L).RMS_FFN.all);
      end loop;
      Add (Into.RMS_Final.all, G.RMS_Final.all);
   end Add_Norms;

   --  train.py's get_lr, its operations in its order, in double.
   function Learning_Rate (S : Schedule; Iter : Natural) return Long_Float is
      Pi : constant Long_Float := 3.14159265358979323846;  --  math.pi
   begin
      if Iter < S.Warmup_Iters then
         return S.Learning_Rate * Long_Float (Iter)
           / Long_Float (S.Warmup_Iters);
      elsif Iter > S.LR_Decay_Iters then
         return S.Min_LR;
      else
         declare
            Ratio : constant Long_Float :=
              Long_Float (Iter - S.Warmup_Iters)
              / Long_Float (S.LR_Decay_Iters - S.Warmup_Iters);
            Coeff : constant Long_Float :=
              0.5 * (1.0 + Math.Long_Cos (Pi * Ratio));
         begin
            return S.Min_LR + Coeff * (S.Learning_Rate - S.Min_LR);
         end;
      end if;
   end Learning_Rate;

   --  The sum of a tensor's squares, in double: each row's, then the
   --  rows', so no running sum gathers more than a row's or a tensor's
   --  terms.  Summed in one run, an untied model's 24.4 million squares
   --  came out 9e-12 from torch's.
   generic
      type Row is (<>);
      type Col is (<>);
      type Matrix is array (Row range <>, Col range <>) of Real;
   function Matrix_Squares (M : Matrix) return Long_Float;

   function Matrix_Squares (M : Matrix) return Long_Float is
      Total : Long_Float := 0.0;
   begin
      for R in M'Range (1) loop
         declare
            Row_Sum : Long_Float := 0.0;
         begin
            for C in M'Range (2) loop
               Row_Sum :=
                 Row_Sum + Long_Float (M (R, C)) * Long_Float (M (R, C));
            end loop;
            Total := Total + Row_Sum;
         end;
      end loop;
      return Total;
   end Matrix_Squares;

   function Squares is new Matrix_Squares
     (Dim_Index, Dim_Index, Dim_Dim_Matrix);
   function Squares is new Matrix_Squares
     (KV_Index, Dim_Index, KV_Dim_Matrix);
   function Squares is new Matrix_Squares
     (Hidden_Index, Dim_Index, Hidden_Dim_Matrix);
   function Squares is new Matrix_Squares
     (Dim_Index, Hidden_Index, Dim_Hidden_Matrix);
   function Squares is new Matrix_Squares
     (Vocab_Index, Dim_Index, Vocab_Dim_Matrix);

   function Squares (V : Dim_Array) return Long_Float is
      Total : Long_Float := 0.0;
   begin
      for X of V loop
         Total := Total + Long_Float (X) * Long_Float (X);
      end loop;
      return Total;
   end Squares;

   procedure Clip_Gradients
     (G : E.Weights; Max_Norm : Long_Float; Norm : out Long_Float)
   is
      Sum   : Long_Float := Squares (G.Token_Embedding.all);
      Coeff : Real;
   begin
      for LG of G.Layers.all loop
         Sum := Sum + Squares (LG.RMS_Att.all);
         Sum := Sum + Squares (LG.Wq.all);
         Sum := Sum + Squares (LG.Wk.all);
         Sum := Sum + Squares (LG.Wv.all);
         Sum := Sum + Squares (LG.Wo.all);
         Sum := Sum + Squares (LG.RMS_FFN.all);
         Sum := Sum + Squares (LG.W1.all);
         Sum := Sum + Squares (LG.W2.all);
         Sum := Sum + Squares (LG.W3.all);
      end loop;
      Sum := Sum + Squares (G.RMS_Final.all);
      if G.Classifier /= G.Token_Embedding then
         Sum := Sum + Squares (G.Classifier.all);
      end if;
      Norm := Math.Long_Sqrt (Sum);
      Coeff := Real (Long_Float'Min (1.0, Max_Norm / (Norm + 1.0E-6)));

      for V of G.Token_Embedding.all loop
         V := V * Coeff;
      end loop;
      for LG of G.Layers.all loop
         for V of LG.RMS_Att.all loop
            V := V * Coeff;
         end loop;
         for V of LG.Wq.all loop
            V := V * Coeff;
         end loop;
         for V of LG.Wk.all loop
            V := V * Coeff;
         end loop;
         for V of LG.Wv.all loop
            V := V * Coeff;
         end loop;
         for V of LG.Wo.all loop
            V := V * Coeff;
         end loop;
         for V of LG.RMS_FFN.all loop
            V := V * Coeff;
         end loop;
         for V of LG.W1.all loop
            V := V * Coeff;
         end loop;
         for V of LG.W2.all loop
            V := V * Coeff;
         end loop;
         for V of LG.W3.all loop
            V := V * Coeff;
         end loop;
      end loop;
      for V of G.RMS_Final.all loop
         V := V * Coeff;
      end loop;
      if G.Classifier /= G.Token_Embedding then
         for V of G.Classifier.all loop
            V := V * Coeff;
         end loop;
      end if;
   end Clip_Gradients;

   procedure Allocate (W : E.Weights; S : out Optimizer_State) is
   begin
      Allocate_Gradients (W, S.M);
      Allocate_Gradients (W, S.V);
      S.Step := 0;
   end Allocate;

   function Constants
     (Settings     : AdamW_Settings;
      LR           : Long_Float;
      Weight_Decay : Long_Float;
      Step         : Positive) return Optimizer.Step_Constants
   is
      T     : constant Long_Float := Long_Float (Step);
      Bias1 : constant Long_Float := 1.0 - Math.Long_Pow (Settings.Beta1, T);
      Bias2 : constant Long_Float := 1.0 - Math.Long_Pow (Settings.Beta2, T);
   begin
      return
        (Decay      => Real (1.0 - LR * Weight_Decay),
         Lerp       => Real (1.0 - Settings.Beta1),
         Beta2      => Real (Settings.Beta2),
         Lerp2      => Real (1.0 - Settings.Beta2),
         Bias2_Sqrt => Real (Math.Long_Pow (Bias2, 0.5)),
         Eps        => Real (Settings.Eps),
         Neg_Step   => Real (-(LR / Bias1)));
   end Constants;

   --  Optimizer.Update on every element of one tensor.
   generic
      type Row is (<>);
      type Col is (<>);
      type Matrix is array (Row range <>, Col range <>) of Real;
   procedure Update_Matrix
     (P, M, V : in out Matrix; G : Matrix; K : Optimizer.Step_Constants);

   procedure Update_Matrix
     (P, M, V : in out Matrix; G : Matrix; K : Optimizer.Step_Constants) is
   begin
      for R in P'Range (1) loop
         for C in P'Range (2) loop
            Optimizer.Update (P (R, C), M (R, C), V (R, C), G (R, C), K);
         end loop;
      end loop;
   end Update_Matrix;

   procedure Update_Dim_Dim is new Update_Matrix
     (Dim_Index, Dim_Index, Dim_Dim_Matrix);
   procedure Update_KV_Dim is new Update_Matrix
     (KV_Index, Dim_Index, KV_Dim_Matrix);
   procedure Update_Hidden_Dim is new Update_Matrix
     (Hidden_Index, Dim_Index, Hidden_Dim_Matrix);
   procedure Update_Dim_Hidden is new Update_Matrix
     (Dim_Index, Hidden_Index, Dim_Hidden_Matrix);
   procedure Update_Vocab_Dim is new Update_Matrix
     (Vocab_Index, Dim_Index, Vocab_Dim_Matrix);

   procedure Update_Dim
     (P, M, V : in out Dim_Array; G : Dim_Array;
      K       : Optimizer.Step_Constants) is
   begin
      for J in P'Range loop
         Optimizer.Update (P (J), M (J), V (J), G (J), K);
      end loop;
   end Update_Dim;

   procedure Step
     (W        : E.Weights;
      G        : E.Weights;
      S        : in out Optimizer_State;
      LR       : Long_Float;
      Settings : AdamW_Settings)
   is
      Decayed : Optimizer.Step_Constants;
      Plain   : Optimizer.Step_Constants;
   begin
      S.Step := S.Step + 1;
      Decayed := Constants (Settings, LR, Settings.Weight_Decay, S.Step);
      Plain := Constants (Settings, LR, 0.0, S.Step);

      Update_Vocab_Dim
        (W.Token_Embedding.all, S.M.Token_Embedding.all,
         S.V.Token_Embedding.all, G.Token_Embedding.all, Decayed);
      for L in Layer_Index loop
         declare
            LW : E.Layer_Weights renames W.Layers (L);
            LG : E.Layer_Weights renames G.Layers (L);
            LM : E.Layer_Weights renames S.M.Layers (L);
            LV : E.Layer_Weights renames S.V.Layers (L);
         begin
            Update_Dim
              (LW.RMS_Att.all, LM.RMS_Att.all, LV.RMS_Att.all,
               LG.RMS_Att.all, Plain);
            Update_Dim_Dim
              (LW.Wq.all, LM.Wq.all, LV.Wq.all, LG.Wq.all, Decayed);
            Update_KV_Dim
              (LW.Wk.all, LM.Wk.all, LV.Wk.all, LG.Wk.all, Decayed);
            Update_KV_Dim
              (LW.Wv.all, LM.Wv.all, LV.Wv.all, LG.Wv.all, Decayed);
            Update_Dim_Dim
              (LW.Wo.all, LM.Wo.all, LV.Wo.all, LG.Wo.all, Decayed);
            Update_Dim
              (LW.RMS_FFN.all, LM.RMS_FFN.all, LV.RMS_FFN.all,
               LG.RMS_FFN.all, Plain);
            Update_Hidden_Dim
              (LW.W1.all, LM.W1.all, LV.W1.all, LG.W1.all, Decayed);
            Update_Dim_Hidden
              (LW.W2.all, LM.W2.all, LV.W2.all, LG.W2.all, Decayed);
            Update_Hidden_Dim
              (LW.W3.all, LM.W3.all, LV.W3.all, LG.W3.all, Decayed);
         end;
      end loop;
      Update_Dim
        (W.RMS_Final.all, S.M.RMS_Final.all, S.V.RMS_Final.all,
         G.RMS_Final.all, Plain);
      if W.Classifier /= W.Token_Embedding then
         Update_Vocab_Dim
           (W.Classifier.all, S.M.Classifier.all, S.V.Classifier.all,
            G.Classifier.all, Decayed);
      end if;
   end Step;

end Llamada.Training;
