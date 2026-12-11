with Interfaces;
with System;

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

   ---------------------------------------------------------------------
   --  The step on the GPU: Llamada.GPU's kernels under typed names, so
   --  that each call's matrices must go together.

   function M (X : Dim_Dim_Device) return GPU.Device_Matrix is (X.Matrix);
   function M (X : KV_Dim_Device) return GPU.Device_Matrix is (X.Matrix);
   function M (X : Hidden_Dim_Device) return GPU.Device_Matrix
   is (X.Matrix);
   function M (X : Dim_Hidden_Device) return GPU.Device_Matrix
   is (X.Matrix);
   function M (X : Vocab_Dim_Device) return GPU.Device_Matrix
   is (X.Matrix);
   function M (X : Dim_Device) return GPU.Device_Matrix is (X.Matrix);
   function M (X : Rope_Device) return GPU.Device_Matrix is (X.Matrix);
   function M (X : Dim_Rows_Device) return GPU.Device_Matrix is (X.Matrix);
   function M (X : KV_Rows_Device) return GPU.Device_Matrix is (X.Matrix);
   function M (X : Hidden_Rows_Device) return GPU.Device_Matrix
   is (X.Matrix);
   function M (X : Vocab_Rows_Device) return GPU.Device_Matrix
   is (X.Matrix);
   function M (X : Att_Rows_Device) return GPU.Device_Matrix is (X.Matrix);

   --  The matmul and its backward for Count rows, one instance a weight
   --  shape: Out_Rows are the weight's outputs, In_Rows its inputs.
   generic
      type Out_Rows is private;
      type In_Rows is private;
      type Weight is private;
      with function Out_Of (X : Out_Rows) return GPU.Device_Matrix;
      with function In_Of (X : In_Rows) return GPU.Device_Matrix;
      with function Weight_Of (X : Weight) return GPU.Device_Matrix;
   package Device_Matmuls is
      procedure Matmul_Rows
        (Xout : Out_Rows; X : In_Rows; W : Weight; Count : Positive;
         Space : GPU.Workspace);
      procedure Backward_Input_Rows
        (DX : In_Rows; DY : Out_Rows; W : Weight; Count : Positive;
         Space : GPU.Workspace);
      procedure Backward_Weights_Rows
        (DW : Weight; DY : Out_Rows; X : In_Rows; Count : Positive;
         Space : GPU.Workspace);
   end Device_Matmuls;

   package body Device_Matmuls is

      procedure Matmul_Rows
        (Xout : Out_Rows; X : In_Rows; W : Weight; Count : Positive;
         Space : GPU.Workspace) is
      begin
         GPU.Matmul_Rows (Out_Of (Xout), In_Of (X), Weight_Of (W), Count,
                          Space);
      end Matmul_Rows;

      procedure Backward_Input_Rows
        (DX : In_Rows; DY : Out_Rows; W : Weight; Count : Positive;
         Space : GPU.Workspace) is
      begin
         GPU.Matmul_Backward_Input_Rows
           (In_Of (DX), Out_Of (DY), Weight_Of (W), Count, Space);
      end Backward_Input_Rows;

      procedure Backward_Weights_Rows
        (DW : Weight; DY : Out_Rows; X : In_Rows; Count : Positive;
         Space : GPU.Workspace) is
      begin
         GPU.Matmul_Backward_Weights_Rows
           (Weight_Of (DW), Out_Of (DY), In_Of (X), Count, Space);
      end Backward_Weights_Rows;

   end Device_Matmuls;

   package Device_Dim_Dim is new Device_Matmuls
     (Dim_Rows_Device, Dim_Rows_Device, Dim_Dim_Device, M, M, M);
   package Device_KV_Dim is new Device_Matmuls
     (KV_Rows_Device, Dim_Rows_Device, KV_Dim_Device, M, M, M);
   package Device_Hidden_Dim is new Device_Matmuls
     (Hidden_Rows_Device, Dim_Rows_Device, Hidden_Dim_Device, M, M, M);
   package Device_Dim_Hidden is new Device_Matmuls
     (Dim_Rows_Device, Hidden_Rows_Device, Dim_Hidden_Device, M, M, M);
   package Device_Vocab_Dim is new Device_Matmuls
     (Vocab_Rows_Device, Dim_Rows_Device, Vocab_Dim_Device, M, M, M);
   use Device_Dim_Dim, Device_KV_Dim, Device_Hidden_Dim, Device_Dim_Hidden,
       Device_Vocab_Dim;

   procedure Embed_Rows
     (X : Dim_Rows_Device; Embedding : Vocab_Dim_Device; Count : Positive;
      Space : GPU.Workspace) is
   begin
      GPU.Embed_Rows (M (X), M (Embedding), Count, Space);
   end Embed_Rows;

   procedure RMS_Norm_Rows
     (O, X : Dim_Rows_Device; Weight : Dim_Device; Count : Positive;
      Space : GPU.Workspace) is
   begin
      GPU.RMS_Norm_Rows (M (O), M (X), M (Weight), Count, Space);
   end RMS_Norm_Rows;

   procedure Rope_Rows
     (Q : Dim_Rows_Device; K : KV_Rows_Device; Table : Rope_Device;
      Count : Positive; Backward : Boolean; Space : GPU.Workspace) is
   begin
      GPU.Rope_Rows
        (M (Q), M (K), M (Table), Head_Size, Count, Backward, Space);
   end Rope_Rows;

   procedure Attention_Rows
     (Xb : Dim_Rows_Device; Att : Att_Rows_Device; Q : Dim_Rows_Device;
      Keys, Values : KV_Rows_Device; Count : Positive;
      Space : GPU.Workspace) is
   begin
      GPU.Attention_Rows
        (M (Xb), M (Att), M (Q), M (Keys), M (Values), Head_Size, Count,
         Space);
   end Attention_Rows;

   procedure Add_Rows
     (Into, A, B : Dim_Rows_Device; Count : Positive;
      Space : GPU.Workspace) is
   begin
      GPU.Add_Rows (M (Into), M (A), M (B), Count, Space);
   end Add_Rows;

   procedure SwiGLU_Rows
     (H, Hb, Hb2 : Hidden_Rows_Device; Count : Positive;
      Space : GPU.Workspace) is
   begin
      GPU.SwiGLU_Rows (M (H), M (Hb), M (Hb2), Count, Space);
   end SwiGLU_Rows;

   procedure Cross_Entropy_Rows
     (E_Rows, Logits : Vocab_Rows_Device; Count : Positive;
      Space : GPU.Workspace) is
   begin
      GPU.Cross_Entropy_Rows (M (E_Rows), M (Logits), Count, Space);
   end Cross_Entropy_Rows;

   procedure Cross_Entropy_Backward_Rows
     (D : Vocab_Rows_Device; Count, N : Positive; Space : GPU.Workspace) is
   begin
      GPU.Cross_Entropy_Backward_Rows (M (D), Count, N, Space);
   end Cross_Entropy_Backward_Rows;

   procedure RMS_Norm_Backward_Rows
     (DX : Dim_Rows_Device; DWeight : Dim_Device;
      DOut, X : Dim_Rows_Device; Weight : Dim_Device; Count : Positive;
      Space : GPU.Workspace) is
   begin
      GPU.RMS_Norm_Backward_Rows
        (M (DX), M (DWeight), M (DOut), M (X), M (Weight), Count, Space);
   end RMS_Norm_Backward_Rows;

   procedure SwiGLU_Backward_Rows
     (DHb, DHb2, DH, Hb, Hb2 : Hidden_Rows_Device; Count : Positive;
      Space : GPU.Workspace) is
   begin
      GPU.SwiGLU_Backward_Rows
        (M (DHb), M (DHb2), M (DH), M (Hb), M (Hb2), Count, Space);
   end SwiGLU_Backward_Rows;

   procedure Attention_Backward_Rows
     (DQ : Dim_Rows_Device; DKeys, DValues : KV_Rows_Device;
      DS : Att_Rows_Device; DXb : Dim_Rows_Device; Att : Att_Rows_Device;
      Q : Dim_Rows_Device; Keys, Values : KV_Rows_Device; Count : Positive;
      Space : GPU.Workspace) is
   begin
      GPU.Attention_Backward_Rows
        (M (DQ), M (DKeys), M (DValues), M (DS), M (DXb), M (Att), M (Q),
         M (Keys), M (Values), Head_Size, Count, Space);
   end Attention_Backward_Rows;

   procedure Embedding_Backward
     (DE : Vocab_Dim_Device; DX : Dim_Rows_Device; Count : Positive;
      Space : GPU.Workspace) is
   begin
      GPU.Embedding_Backward (M (DE), M (DX), Count, Space);
   end Embedding_Backward;

   procedure Zero (X : KV_Rows_Device; Space : GPU.Workspace) is
   begin
      GPU.Zero (M (X), Space);
   end Zero;

   --  The window's token ids, as the GPU takes them (32-bit words).
   type Id_Array is array (Position range <>) of Interfaces.Unsigned_32;

   function Ids (Tokens : Token_Sequence) return Id_Array is
      R : Id_Array (Tokens'Range);
   begin
      for T in Tokens'Range loop
         R (T) := Interfaces.Unsigned_32 (Tokens (T));
      end loop;
      return R;
   end Ids;

   Positions : constant Positive := Natural (Position'Last) + 1;
   Dim       : constant Positive := Natural (Dim_Index'Last) + 1;
   KV        : constant Positive := Natural (KV_Index'Last) + 1;
   Hidden    : constant Positive := Natural (Hidden_Index'Last) + 1;
   Vocab     : constant Positive := Natural (Vocab_Index'Last) + 1;
   Att_Width : constant Positive := Natural (Att_Index'Last) + 1;

   --  Rows on the device for every position, zero-filled.
   procedure Zeros (X : out Dim_Rows_Device) is
   begin
      GPU.Allocate_Zero (X.Matrix, Positions, Dim);
   end Zeros;
   procedure Zeros (X : out KV_Rows_Device) is
   begin
      GPU.Allocate_Zero (X.Matrix, Positions, KV);
   end Zeros;
   procedure Zeros (X : out Hidden_Rows_Device) is
   begin
      GPU.Allocate_Zero (X.Matrix, Positions, Hidden);
   end Zeros;
   procedure Zeros (X : out Vocab_Rows_Device) is
   begin
      GPU.Allocate_Zero (X.Matrix, Positions, Vocab);
   end Zeros;
   procedure Zeros (X : out Att_Rows_Device) is
   begin
      GPU.Allocate_Zero (X.Matrix, Positions, Att_Width);
   end Zeros;

   procedure Allocate (D : out Device_Activations) is
   begin
      for LD of D.Layers loop
         Zeros (LD.X);
         Zeros (LD.Xb_Att);
         Zeros (LD.Q);
         Zeros (LD.Keys);
         Zeros (LD.Values);
         Zeros (LD.Att);
         Zeros (LD.Xb_Out);
         Zeros (LD.X_Mid);
         Zeros (LD.Xb_FFN);
         Zeros (LD.Hb);
         Zeros (LD.Hb2);
         Zeros (LD.H);
      end loop;
      Zeros (D.X_Out);
      Zeros (D.X_Norm);
      Zeros (D.Xb);
      Zeros (D.Logits);
      Zeros (D.E);
   end Allocate;

   procedure Allocate (D : out Device_Backward_State) is
   begin
      Zeros (D.DX);
      Zeros (D.DM);
      Zeros (D.D1);
      Zeros (D.D2);
      Zeros (D.D3);
      Zeros (D.DQ);
      Zeros (D.DKeys);
      Zeros (D.DValues);
      Zeros (D.DS);
      Zeros (D.DH);
      Zeros (D.DHb);
      Zeros (D.DHb2);
   end Allocate;

   --  RoPE's table, a row a position, Head_Size floats a row.
   type Rope_Table is
     array (Position, Natural range 0 .. Head_Size - 1) of Real;
   type Rope_Table_Ref is access Rope_Table;

   --  A matrix of W on the device: Upload copies, Refresh copies again.
   procedure Upload (D : out GPU.Device_Matrix; From : System.Address;
                     Rows, Cols : Positive) is
   begin
      GPU.Upload (D, From, Rows, Cols);
   end Upload;

   procedure Upload
     (W : E.Weights; D : out Device_Weights; How : GPU.Precision)
   is
      --  RoPE's cosines and sines, a row a position: for each pair of a
      --  head, what Rope computes for it (Math.Cos and Math.Sin of
      --  Math.Rope_Angle), on the CPU.
      Table : constant Rope_Table_Ref := new Rope_Table;
   begin
      D.How := How;
      for L in Layer_Index loop
         declare
            LW : E.Layer_Weights renames W.Layers (L);
            LD : Device_Layer renames D.Layers (L);
         begin
            Upload (LD.RMS_Att.Matrix, LW.RMS_Att.all'Address, 1, Dim);
            Upload (LD.RMS_FFN.Matrix, LW.RMS_FFN.all'Address, 1, Dim);
            Upload (LD.Wq.Matrix, LW.Wq.all'Address, Dim, Dim);
            Upload (LD.Wk.Matrix, LW.Wk.all'Address, KV, Dim);
            Upload (LD.Wv.Matrix, LW.Wv.all'Address, KV, Dim);
            Upload (LD.Wo.Matrix, LW.Wo.all'Address, Dim, Dim);
            Upload (LD.W1.Matrix, LW.W1.all'Address, Hidden, Dim);
            Upload (LD.W2.Matrix, LW.W2.all'Address, Dim, Hidden);
            Upload (LD.W3.Matrix, LW.W3.all'Address, Hidden, Dim);
         end;
      end loop;
      Upload (D.RMS_Final.Matrix, W.RMS_Final.all'Address, 1, Dim);
      Upload (D.Embedding.Matrix, W.Token_Embedding.all'Address, Vocab,
              Dim);
      if W.Classifier = W.Token_Embedding then
         D.Classifier := (Matrix => D.Embedding.Matrix);
      else
         Upload (D.Classifier.Matrix, W.Classifier.all'Address, Vocab, Dim);
      end if;
      for T in Position loop
         for P in 0 .. Head_Size / 2 - 1 loop
            declare
               Val : constant Real :=
                 Math.Rope_Angle (Natural (T), 2 * P, Head_Size);
            begin
               Table (T, 2 * P) := Math.Cos (Val);
               Table (T, 2 * P + 1) := Math.Sin (Val);
            end;
         end loop;
      end loop;
      Upload (D.Rope.Matrix, Table.all'Address, Positions, Head_Size);
   end Upload;

   --  A matmul for every position of X: Kernel a position at a time.  One
   --  instance a weight shape, so a call with rows and weights that don't
   --  go together doesn't compile.
   generic
      type Out_Vector is private;
      type In_Vector is private;
      type Out_Rows is array (Position range <>) of Out_Vector;
      type In_Rows is array (Position range <>) of In_Vector;
      type Weights (<>) is private;
      with procedure Kernel
        (Xout : out Out_Vector; X : In_Vector; W : Weights);
   procedure Rows_Matmul (Xout : out Out_Rows; X : In_Rows; W : Weights)
     with Pre => Xout'First = X'First and then Xout'Last = X'Last;

   procedure Rows_Matmul (Xout : out Out_Rows; X : In_Rows; W : Weights) is
   begin
      for T in X'Range loop
         Kernel (Xout (T), X (T), W);
      end loop;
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
      Matmul_Dim_Dim);                                 --  Wq, Wo
   procedure Matmul_Rows is new Rows_Matmul
     (KV_Vector, Dim_Vector, KV_Rows, Dim_Rows, KV_Dim_Matrix,
      Matmul_KV_Dim);                                  --  Wk, Wv
   procedure Matmul_Rows is new Rows_Matmul
     (Hidden_Vector, Dim_Vector, Hidden_Rows, Dim_Rows, Hidden_Dim_Matrix,
      Matmul_Hidden_Dim);                              --  W1, W3
   procedure Matmul_Rows is new Rows_Matmul
     (Dim_Vector, Hidden_Vector, Dim_Rows, Hidden_Rows, Dim_Hidden_Matrix,
      Matmul_Dim_Hidden);                              --  W2
   procedure Matmul_Rows is new Rows_Matmul
     (Vocab_Vector, Dim_Vector, Vocab_Rows, Dim_Rows, Vocab_Dim_Matrix,
      Matmul_Vocab_Dim);                               --  the classifier

   procedure Forward_On_CPU
     (W      : E.Weights;
      A      : in out Activations;
      Tokens : Token_Sequence)
   is
      R      : constant Token_Sequence := Tokens;  --  for its range
      X0     : Dim_Rows renames A.Layers (Layer_Index'First).X.all;
      Xb     : Dim_Rows renames A.Xb_Rows.all;
      K_Rows : KV_Rows renames A.K_Rows.all;
      V_Rows : KV_Rows renames A.V_Rows.all;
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
            --  Engine.Forward's statements for this layer, each for every
            --  position before the next: a position's values depend only
            --  on its own row, but for attention, which needs this layer's
            --  rows 0 .. T, all of them cached first.

            --  Attention block: norm, project to q, k, v, rotate q and k,
            --  cache k and v, then attend over rows 0 .. T.
            for T in R'Range loop
               RMS_Norm (LA.Xb_Att (T), LA.X (T), LW.RMS_Att.all);
            end loop;
            Matmul_Rows (LA.Q (R'Range), LA.Xb_Att (R'Range), LW.Wq.all);
            Matmul_Rows (K_Rows (R'Range), LA.Xb_Att (R'Range), LW.Wk.all);
            Matmul_Rows (V_Rows (R'Range), LA.Xb_Att (R'Range), LW.Wv.all);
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
            Matmul_Rows (Xb (R'Range), LA.Xb_Out (R'Range), LW.Wo.all);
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
            Matmul_Rows (LA.Hb (R'Range), LA.Xb_FFN (R'Range), LW.W1.all);
            Matmul_Rows (LA.Hb2 (R'Range), LA.Xb_FFN (R'Range), LW.W3.all);
            for T in R'Range loop
               LA.H (T) := LA.Hb (T);
               SwiGLU (LA.H (T), LA.Hb2 (T));
            end loop;
            Matmul_Rows (Xb (R'Range), LA.H (R'Range), LW.W2.all);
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
      Matmul_Rows (A.Logits (R'Range), A.X_Norm (R'Range), W.Classifier.all);
   end Forward_On_CPU;

   --  Forward_On_CPU's statements, each on the GPU for every position, in
   --  the same order: the GPU's kernels compute each value as the CPU's
   --  do.  The keys and values go straight into the caches (the CPU's go
   --  through K_Rows and V_Rows), and are rotated there.
   procedure Forward_On_Device
     (A      : in out Activations;
      Tokens : Token_Sequence;
      D      : Device_Weights)
   is
      Count  : constant Positive := Tokens'Length;
      Space  : GPU.Workspace renames A.Device;
      AD     : Device_Activations renames A.Dev;
      Tokens_Ids : constant Id_Array := Ids (Tokens);
   begin
      GPU.Set_Precision (Space, D.How);
      GPU.Upload_Tokens (Tokens_Ids'Address, Count, Space);
      Embed_Rows (AD.Layers (Layer_Index'First).X, D.Embedding, Count, Space);

      for L in Layer_Index loop
         declare
            LD     : Device_Layer renames D.Layers (L);
            LA     : Device_Layer_Activations renames AD.Layers (L);
            X_Next : constant Dim_Rows_Device :=
              (if L = Layer_Index'Last then AD.X_Out
               else AD.Layers (L + 1).X);
         begin
            --  Attention block.
            RMS_Norm_Rows (LA.Xb_Att, LA.X, LD.RMS_Att, Count, Space);
            Matmul_Rows (LA.Q, LA.Xb_Att, LD.Wq, Count, Space);
            Matmul_Rows (LA.Keys, LA.Xb_Att, LD.Wk, Count, Space);
            Matmul_Rows (LA.Values, LA.Xb_Att, LD.Wv, Count, Space);
            Rope_Rows (LA.Q, LA.Keys, D.Rope, Count, False, Space);
            Attention_Rows
              (LA.Xb_Out, LA.Att, LA.Q, LA.Keys, LA.Values, Count, Space);
            Matmul_Rows (AD.Xb, LA.Xb_Out, LD.Wo, Count, Space);
            Add_Rows (LA.X_Mid, LA.X, AD.Xb, Count, Space);

            --  FFN block.
            RMS_Norm_Rows (LA.Xb_FFN, LA.X_Mid, LD.RMS_FFN, Count, Space);
            Matmul_Rows (LA.Hb, LA.Xb_FFN, LD.W1, Count, Space);
            Matmul_Rows (LA.Hb2, LA.Xb_FFN, LD.W3, Count, Space);
            SwiGLU_Rows (LA.H, LA.Hb, LA.Hb2, Count, Space);
            Matmul_Rows (AD.Xb, LA.H, LD.W2, Count, Space);
            Add_Rows (X_Next, LA.X_Mid, AD.Xb, Count, Space);
         end;
      end loop;

      RMS_Norm_Rows (AD.X_Norm, AD.X_Out, D.RMS_Final, Count, Space);
      Matmul_Rows (AD.Logits, AD.X_Norm, D.Classifier, Count, Space);
   end Forward_On_Device;

   procedure Forward
     (W      : E.Weights;
      A      : in out Activations;
      Tokens : Token_Sequence;
      On     : access constant Device_Weights := null) is
   begin
      if On = null then
         Forward_On_CPU (W, A, Tokens);
         A.On_Device := False;
         A.Loss_Count := 0;
      else
         if not GPU.Is_Created (A.Device) then
            GPU.Create (A.Device);
         end if;
         --  The activations on the GPU, the first time (Rows is 0 until
         --  a matrix is allocated).
         if GPU.Rows (M (A.Dev.Logits)) = 0 then
            Allocate (A.Dev);
         end if;
         Forward_On_Device (A, Tokens, On.all);
         A.On_Device := True;
         A.Loss_Count := 0;
      end if;
   end Forward;

   procedure Download (A : Activations) is
      procedure Get (To : System.Address; X : GPU.Device_Matrix) is
      begin
         GPU.Download (To, X, A.Device);
      end Get;
   begin
      for L in Layer_Index loop
         declare
            LA : Layer_Activations renames A.Layers (L);
            LD : Device_Layer_Activations renames A.Dev.Layers (L);
         begin
            Get (LA.X.all'Address, M (LD.X));
            Get (LA.Xb_Att.all'Address, M (LD.Xb_Att));
            Get (LA.Q.all'Address, M (LD.Q));
            Get (LA.Keys.all'Address, M (LD.Keys));
            Get (LA.Values.all'Address, M (LD.Values));
            Get (LA.Att.all'Address, M (LD.Att));
            Get (LA.Xb_Out.all'Address, M (LD.Xb_Out));
            Get (LA.X_Mid.all'Address, M (LD.X_Mid));
            Get (LA.Xb_FFN.all'Address, M (LD.Xb_FFN));
            Get (LA.Hb.all'Address, M (LD.Hb));
            Get (LA.Hb2.all'Address, M (LD.Hb2));
            Get (LA.H.all'Address, M (LD.H));
         end;
      end loop;
      Get (A.X_Out.all'Address, M (A.Dev.X_Out));
      Get (A.X_Norm.all'Address, M (A.Dev.X_Norm));
      Get (A.Logits.all'Address, M (A.Dev.Logits));
   end Download;

   procedure Loss
     (A       : in out Activations;
      Targets : Token_Sequence;
      Losses  : out Position_Values;
      Mean    : out Real)
   is
      Sum : Long_Float := 0.0;
   begin
      if A.On_Device then
         declare
            Count   : constant Positive := Targets'Length;
            Wanted  : constant Id_Array := Ids (Targets);
            Sums    : array (Targets'Range) of Long_Float;
            Shifted : Position_Values (Targets'Range);
         begin
            GPU.Upload_Targets (Wanted'Address, Count, A.Device);
            Cross_Entropy_Rows (A.Dev.E, A.Dev.Logits, Count, A.Device);
            GPU.Loss_Values (Sums'Address, Shifted'Address, Count, A.Device);
            A.Loss_Targets (Targets'Range) := Targets;
            A.Loss_Count := Count;
            --  Cross_Entropy's last lines, on the GPU's sum.
            for T in Targets'Range loop
               Losses (T) :=
                 -(Shifted (T)
                   - Math.Log
                       (Real (Long_Float'Min
                                (Sums (T), Long_Float (Real'Last)))));
            end loop;
         end;
      else
         for T in Targets'Range loop
            Losses (T) := Cross_Entropy (A.Logits (T), Targets (T));
         end loop;
      end if;
      for T in Targets'Range loop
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

   --  Backward's batched matmuls, as Rows_Matmul is Forward's: DX (T) :=
   --  W' * DY (T) for every position (Rows_Input), and DW += DY (T) * X (T)'
   --  for T in order (Rows_Weights), Kernel a position at a time.
   generic
      type DX_Vector is private;
      type DY_Vector is private;
      type DX_Rows is array (Position range <>) of DX_Vector;
      type DY_Rows is array (Position range <>) of DY_Vector;
      type Weights (<>) is private;
      with procedure Kernel
        (DX : out DX_Vector; DY : DY_Vector; W : Weights);
   procedure Rows_Input (DX : out DX_Rows; DY : DY_Rows; W : Weights)
     with Pre => DX'First = DY'First and then DX'Last = DY'Last;

   procedure Rows_Input (DX : out DX_Rows; DY : DY_Rows; W : Weights) is
   begin
      for T in DY'Range loop
         Kernel (DX (T), DY (T), W);
      end loop;
   end Rows_Input;

   generic
      type DY_Vector is private;
      type X_Vector is private;
      type DY_Rows is array (Position range <>) of DY_Vector;
      type X_Rows is array (Position range <>) of X_Vector;
      type Weights (<>) is private;
      with procedure Kernel
        (DW : in out Weights; DY : DY_Vector; X : X_Vector);
   procedure Rows_Weights (DW : in out Weights; DY : DY_Rows; X : X_Rows)
     with Pre => DY'First = X'First and then DY'Last = X'Last;

   procedure Rows_Weights (DW : in out Weights; DY : DY_Rows; X : X_Rows) is
   begin
      for T in DY'Range loop
         Kernel (DW, DY (T), X (T));
      end loop;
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
      Input_Dim_Dim);                                   --  Wq, Wo
   procedure Backward_Input_Rows is new Rows_Input
     (Dim_Vector, KV_Vector, Dim_Rows, KV_Rows, KV_Dim_Matrix,
      Input_KV_Dim);                                    --  Wk, Wv
   procedure Backward_Input_Rows is new Rows_Input
     (Dim_Vector, Hidden_Vector, Dim_Rows, Hidden_Rows, Hidden_Dim_Matrix,
      Input_Hidden_Dim);                                --  W1, W3
   procedure Backward_Input_Rows is new Rows_Input
     (Hidden_Vector, Dim_Vector, Hidden_Rows, Dim_Rows, Dim_Hidden_Matrix,
      Input_Dim_Hidden);                                --  W2
   procedure Backward_Input_Rows is new Rows_Input
     (Dim_Vector, Vocab_Vector, Dim_Rows, Vocab_Rows, Vocab_Dim_Matrix,
      Input_Vocab_Dim);                                 --  the classifier

   procedure Backward_Weights_Rows is new Rows_Weights
     (Dim_Vector, Dim_Vector, Dim_Rows, Dim_Rows, Dim_Dim_Matrix,
      Weights_Dim_Dim);                                 --  Wq, Wo
   procedure Backward_Weights_Rows is new Rows_Weights
     (KV_Vector, Dim_Vector, KV_Rows, Dim_Rows, KV_Dim_Matrix,
      Weights_KV_Dim);                                  --  Wk, Wv
   procedure Backward_Weights_Rows is new Rows_Weights
     (Hidden_Vector, Dim_Vector, Hidden_Rows, Dim_Rows, Hidden_Dim_Matrix,
      Weights_Hidden_Dim);                              --  W1, W3
   procedure Backward_Weights_Rows is new Rows_Weights
     (Dim_Vector, Hidden_Vector, Dim_Rows, Hidden_Rows, Dim_Hidden_Matrix,
      Weights_Dim_Hidden);                              --  W2
   procedure Backward_Weights_Rows is new Rows_Weights
     (Vocab_Vector, Dim_Vector, Vocab_Rows, Dim_Rows, Vocab_Dim_Matrix,
      Weights_Vocab_Dim);                               --  the classifier

   --  Forward's statements in reverse, each through its backward kernel,
   --  each step for every position before the next (as in Forward: a
   --  position's values depend on its own rows, and what several add
   --  into, a weight's gradient or a cached key's, they add in position
   --  order either way).  Gradients flowing into one activation from two
   --  places add up: the residual stream's (its own and its branch's),
   --  xb's (from q, k and v, or from W1 and W3), a cached key's or
   --  value's (from every position that attends to it).
   procedure Backward_On_CPU
     (W       : E.Weights;
      A       : Activations;
      Tokens  : Token_Sequence;
      Targets : Token_Sequence;
      G       : E.Weights;
      B       : in out Backward_State;
      N       : Positive)
   is
      R  : constant Token_Sequence := Targets;  --  for its range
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
        (G.Classifier.all, B.DLogits (R'Range), A.X_Norm (R'Range));
      Backward_Input_Rows
        (D1 (R'Range), B.DLogits (R'Range), W.Classifier.all);
      for T in R'Range loop
         RMS_Norm_Backward
           (DX (T), G.RMS_Final.all, D1 (T), A.X_Out (T), W.RMS_Final.all);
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
            Backward_Weights_Rows (LG.W2.all, DX (R'Range), LA.H (R'Range));
            Backward_Input_Rows (B.DH (R'Range), DX (R'Range), LW.W2.all);
            for T in R'Range loop
               SwiGLU_Backward
                 (B.DHb (T), B.DHb2 (T), B.DH (T), LA.Hb (T), LA.Hb2 (T));
            end loop;
            Backward_Weights_Rows
              (LG.W1.all, B.DHb (R'Range), LA.Xb_FFN (R'Range));
            Backward_Weights_Rows
              (LG.W3.all, B.DHb2 (R'Range), LA.Xb_FFN (R'Range));
            Backward_Input_Rows (D1 (R'Range), B.DHb (R'Range), LW.W1.all);
            Backward_Input_Rows (D2 (R'Range), B.DHb2 (R'Range), LW.W3.all);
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
              (LG.Wo.all, DM (R'Range), LA.Xb_Out (R'Range));
            Backward_Input_Rows (D1 (R'Range), DM (R'Range), LW.Wo.all);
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
              (LG.Wq.all, B.DQ (R'Range), LA.Xb_Att (R'Range));
            Backward_Weights_Rows
              (LG.Wk.all, B.DK (R'Range), LA.Xb_Att (R'Range));
            Backward_Weights_Rows
              (LG.Wv.all, B.DV (R'Range), LA.Xb_Att (R'Range));
            Backward_Input_Rows (D1 (R'Range), B.DQ (R'Range), LW.Wq.all);
            Backward_Input_Rows (D2 (R'Range), B.DK (R'Range), LW.Wk.all);
            Backward_Input_Rows (D3 (R'Range), B.DV (R'Range), LW.Wv.all);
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
      for T in Tokens'Range loop
         for J in Dim_Index loop
            G.Token_Embedding (Tokens (T), J) :=
              G.Token_Embedding (Tokens (T), J) + DX (T) (J);
         end loop;
      end loop;
   end Backward_On_CPU;

   --  Backward_On_CPU's statements, each on the GPU for every position, in
   --  the same order, on Forward_On_Device's activations: the logits'
   --  gradient in A.Dev.E (the loss's exponentials first, then the
   --  gradient over them), the rotated keys' gradients in place in DKeys
   --  (the CPU's go through DK).
   procedure Backward_On_Device
     (A       : in out Activations;
      Targets : Token_Sequence;
      B       : in out Backward_State;
      N       : Positive;
      D       : Device_Weights;
      DG      : Device_Gradients)
   is
      Count  : constant Positive := Targets'Length;
      Space  : GPU.Workspace renames A.Device;
      AD     : Device_Activations renames A.Dev;
      BD     : Device_Backward_State renames B.Dev;
      Wanted : constant Id_Array := Ids (Targets);
   begin
      GPU.Set_Precision (Space, D.How);
      --  The loss, the classifier and the final rmsnorm: the exponentials
      --  as Loss left them, for the same targets, or computed again.
      if A.Loss_Count /= Count
        or else A.Loss_Targets (Targets'Range) /= Targets
      then
         GPU.Upload_Targets (Wanted'Address, Count, Space);
         Cross_Entropy_Rows (AD.E, AD.Logits, Count, Space);
      end if;
      A.Loss_Count := 0;   --  E becomes the logits' gradient
      Cross_Entropy_Backward_Rows (AD.E, Count, N, Space);
      Backward_Weights_Rows (DG.Classifier, AD.E, AD.X_Norm, Count, Space);
      Backward_Input_Rows (BD.D1, AD.E, D.Classifier, Count, Space);
      RMS_Norm_Backward_Rows
        (BD.DX, DG.RMS_Final, BD.D1, AD.X_Out, D.RMS_Final, Count, Space);

      for L in reverse Layer_Index loop
         declare
            LD  : Device_Layer renames D.Layers (L);
            LDG : Device_Layer renames DG.Layers (L);
            LA  : Device_Layer_Activations renames AD.Layers (L);
         begin
            --  FFN block.
            Backward_Weights_Rows (LDG.W2, BD.DX, LA.H, Count, Space);
            Backward_Input_Rows (BD.DH, BD.DX, LD.W2, Count, Space);
            SwiGLU_Backward_Rows
              (BD.DHb, BD.DHb2, BD.DH, LA.Hb, LA.Hb2, Count, Space);
            Backward_Weights_Rows (LDG.W1, BD.DHb, LA.Xb_FFN, Count, Space);
            Backward_Weights_Rows (LDG.W3, BD.DHb2, LA.Xb_FFN, Count, Space);
            Backward_Input_Rows (BD.D1, BD.DHb, LD.W1, Count, Space);
            Backward_Input_Rows (BD.D2, BD.DHb2, LD.W3, Count, Space);
            Add_Rows (BD.D1, BD.D1, BD.D2, Count, Space);
            RMS_Norm_Backward_Rows
              (BD.D2, LDG.RMS_FFN, BD.D1, LA.X_Mid, LD.RMS_FFN, Count, Space);
            Add_Rows (BD.DM, BD.DX, BD.D2, Count, Space);

            --  Attention block.
            Zero (BD.DKeys, Space);
            Zero (BD.DValues, Space);
            Backward_Weights_Rows (LDG.Wo, BD.DM, LA.Xb_Out, Count, Space);
            Backward_Input_Rows (BD.D1, BD.DM, LD.Wo, Count, Space);
            Attention_Backward_Rows
              (BD.DQ, BD.DKeys, BD.DValues, BD.DS, BD.D1, LA.Att, LA.Q,
               LA.Keys, LA.Values, Count, Space);

            --  RoPE, the q, k and v projections, the attention rmsnorm.
            Rope_Rows (BD.DQ, BD.DKeys, D.Rope, Count, True, Space);
            Backward_Weights_Rows (LDG.Wq, BD.DQ, LA.Xb_Att, Count, Space);
            Backward_Weights_Rows (LDG.Wk, BD.DKeys, LA.Xb_Att, Count, Space);
            Backward_Weights_Rows
              (LDG.Wv, BD.DValues, LA.Xb_Att, Count, Space);
            Backward_Input_Rows (BD.D1, BD.DQ, LD.Wq, Count, Space);
            Backward_Input_Rows (BD.D2, BD.DKeys, LD.Wk, Count, Space);
            Backward_Input_Rows (BD.D3, BD.DValues, LD.Wv, Count, Space);
            Add_Rows (BD.D1, BD.D1, BD.D2, Count, Space);
            Add_Rows (BD.D1, BD.D1, BD.D3, Count, Space);
            RMS_Norm_Backward_Rows
              (BD.D2, LDG.RMS_Att, BD.D1, LA.X, LD.RMS_Att, Count, Space);
            Add_Rows (BD.DX, BD.DM, BD.D2, Count, Space);
         end;
      end loop;

      --  The embedding's rows, the tokens Forward_On_Device uploaded.
      Embedding_Backward (DG.Embedding, BD.DX, Count, Space);
   end Backward_On_Device;

   procedure Backward
     (W       : E.Weights;
      A       : in out Activations;
      Tokens  : Token_Sequence;
      Targets : Token_Sequence;
      G       : E.Weights;
      B       : in out Backward_State;
      Count   : Natural := 0;
      On      : access constant Device_Weights := null;
      DG      : access constant Device_Gradients := null)
   is
      N : constant Positive := (if Count = 0 then Targets'Length else Count);
   begin
      if On = null then
         Backward_On_CPU (W, A, Tokens, Targets, G, B, N);
      else
         if not B.On_Device then
            Allocate (B.Dev);
            B.On_Device := True;
         end if;
         Backward_On_Device (A, Targets, B, N, On.all, DG.all);
      end if;
   end Backward;

   procedure Allocate (W : E.Weights; DG : out Device_Gradients) is
   begin
      for LDG of DG.Layers loop
         GPU.Allocate_Zero (LDG.RMS_Att.Matrix, 1, Dim);
         GPU.Allocate_Zero (LDG.RMS_FFN.Matrix, 1, Dim);
         GPU.Allocate_Zero (LDG.Wq.Matrix, Dim, Dim);
         GPU.Allocate_Zero (LDG.Wk.Matrix, KV, Dim);
         GPU.Allocate_Zero (LDG.Wv.Matrix, KV, Dim);
         GPU.Allocate_Zero (LDG.Wo.Matrix, Dim, Dim);
         GPU.Allocate_Zero (LDG.W1.Matrix, Hidden, Dim);
         GPU.Allocate_Zero (LDG.W2.Matrix, Dim, Hidden);
         GPU.Allocate_Zero (LDG.W3.Matrix, Hidden, Dim);
      end loop;
      GPU.Allocate_Zero (DG.RMS_Final.Matrix, 1, Dim);
      GPU.Allocate_Zero (DG.Embedding.Matrix, Vocab, Dim);
      if W.Classifier = W.Token_Embedding then
         DG.Classifier := DG.Embedding;
      else
         GPU.Allocate_Zero (DG.Classifier.Matrix, Vocab, Dim);
      end if;
   end Allocate;

   --  Each tensor of DG once (the classifier, when tied, is the
   --  embedding), with Into's of the same name.
   generic
      with procedure Each (M : GPU.Device_Matrix; Into : GPU.Device_Matrix);
   procedure For_Each_Tensor (DG, Into : Device_Gradients);

   procedure For_Each_Tensor (DG, Into : Device_Gradients) is
      use type GPU.Device_Matrix;
   begin
      for L in Layer_Index loop
         declare
            F : Device_Layer renames DG.Layers (L);
            T : Device_Layer renames Into.Layers (L);
         begin
            Each (M (F.RMS_Att), M (T.RMS_Att));
            Each (M (F.Wq), M (T.Wq));
            Each (M (F.Wk), M (T.Wk));
            Each (M (F.Wv), M (T.Wv));
            Each (M (F.Wo), M (T.Wo));
            Each (M (F.RMS_FFN), M (T.RMS_FFN));
            Each (M (F.W1), M (T.W1));
            Each (M (F.W2), M (T.W2));
            Each (M (F.W3), M (T.W3));
         end;
      end loop;
      Each (M (DG.RMS_Final), M (Into.RMS_Final));
      Each (M (DG.Embedding), M (Into.Embedding));
      if M (DG.Classifier) /= M (DG.Embedding) then
         Each (M (DG.Classifier), M (Into.Classifier));
      end if;
   end For_Each_Tensor;

   procedure Zero (DG : Device_Gradients; Space : GPU.Workspace) is
      procedure Zero_One (X : GPU.Device_Matrix; Into : GPU.Device_Matrix) is
         pragma Unreferenced (Into);
      begin
         GPU.Zero (X, Space);
      end Zero_One;
      procedure Zero_All is new For_Each_Tensor (Zero_One);
   begin
      Zero_All (DG, DG);
   end Zero;

   procedure Add
     (Into : Device_Gradients; DG : Device_Gradients; Space : GPU.Workspace)
   is
      procedure Add_One (X : GPU.Device_Matrix; To : GPU.Device_Matrix) is
      begin
         GPU.Add (To, X, Space);
      end Add_One;
      procedure Add_All is new For_Each_Tensor (Add_One);
   begin
      Add_All (DG, Into);
   end Add;

   procedure Download
     (DG : Device_Gradients; G : E.Weights; Space : GPU.Workspace)
   is
      procedure Get (To : System.Address; X : GPU.Device_Matrix) is
      begin
         GPU.Download (To, X, Space);
      end Get;
   begin
      for L in Layer_Index loop
         declare
            LDG : Device_Layer renames DG.Layers (L);
            LG  : E.Layer_Weights renames G.Layers (L);
         begin
            Get (LG.RMS_Att.all'Address, M (LDG.RMS_Att));
            Get (LG.RMS_FFN.all'Address, M (LDG.RMS_FFN));
            Get (LG.Wq.all'Address, M (LDG.Wq));
            Get (LG.Wk.all'Address, M (LDG.Wk));
            Get (LG.Wv.all'Address, M (LDG.Wv));
            Get (LG.Wo.all'Address, M (LDG.Wo));
            Get (LG.W1.all'Address, M (LDG.W1));
            Get (LG.W2.all'Address, M (LDG.W2));
            Get (LG.W3.all'Address, M (LDG.W3));
         end;
      end loop;
      Get (G.RMS_Final.all'Address, M (DG.RMS_Final));
      Get (G.Token_Embedding.all'Address, M (DG.Embedding));
      if G.Classifier /= G.Token_Embedding then
         Get (G.Classifier.all'Address, M (DG.Classifier));
      end if;
   end Download;

   procedure Refresh (W : E.Weights; D : Device_Weights) is
   begin
      for L in Layer_Index loop
         declare
            LW : E.Layer_Weights renames W.Layers (L);
            LD : Device_Layer renames D.Layers (L);
         begin
            GPU.Refresh (M (LD.RMS_Att), LW.RMS_Att.all'Address);
            GPU.Refresh (M (LD.RMS_FFN), LW.RMS_FFN.all'Address);
            GPU.Refresh (M (LD.Wq), LW.Wq.all'Address);
            GPU.Refresh (M (LD.Wk), LW.Wk.all'Address);
            GPU.Refresh (M (LD.Wv), LW.Wv.all'Address);
            GPU.Refresh (M (LD.Wo), LW.Wo.all'Address);
            GPU.Refresh (M (LD.W1), LW.W1.all'Address);
            GPU.Refresh (M (LD.W2), LW.W2.all'Address);
            GPU.Refresh (M (LD.W3), LW.W3.all'Address);
         end;
      end loop;
      GPU.Refresh (M (D.RMS_Final), W.RMS_Final.all'Address);
      GPU.Refresh (M (D.Embedding), W.Token_Embedding.all'Address);
      if W.Classifier /= W.Token_Embedding then
         GPU.Refresh (M (D.Classifier), W.Classifier.all'Address);
      end if;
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
