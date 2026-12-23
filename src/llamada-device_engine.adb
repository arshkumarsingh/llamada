with Interfaces;

package body Llamada.Device_Engine is

   Positions : constant Positive := Natural (Position'Last) + 1;
   Dim       : constant Positive := Natural (Dim_Index'Last) + 1;
   KV        : constant Positive := Natural (KV_Index'Last) + 1;
   Hidden    : constant Positive := Natural (Hidden_Index'Last) + 1;
   Vocab     : constant Positive := Natural (Vocab_Index'Last) + 1;
   Att_Width : constant Positive := Natural (Att_Index'Last) + 1;

   --  The matrices inside the typed records, for Llamada.GPU's calls.
   function M (X : T.Dim_Rows_Device) return GPU.Device_Matrix is (X.Matrix);
   function M (X : T.KV_Rows_Device) return GPU.Device_Matrix is (X.Matrix);
   function M (X : T.Hidden_Rows_Device) return GPU.Device_Matrix
   is (X.Matrix);
   function M (X : T.Vocab_Rows_Device) return GPU.Device_Matrix
   is (X.Matrix);
   function M (X : T.Dim_Dim_Device) return GPU.Device_Matrix is (X.Matrix);
   function M (X : T.KV_Dim_Device) return GPU.Device_Matrix is (X.Matrix);
   function M (X : T.Hidden_Dim_Device) return GPU.Device_Matrix
   is (X.Matrix);
   function M (X : T.Dim_Hidden_Device) return GPU.Device_Matrix
   is (X.Matrix);
   function M (X : T.Vocab_Dim_Device) return GPU.Device_Matrix
   is (X.Matrix);

   --  Row Pos of a cache, or of RoPE's table: the device's memory, not a
   --  copy, so what a kernel writes into it is in the cache.
   function Row (C : T.KV_Rows_Device; Pos : Position) return T.KV_Rows_Device
   is ((Matrix => GPU.Rows_Of (C.Matrix, Natural (Pos), 1)));
   function Row (R : T.Rope_Device; Pos : Position) return T.Rope_Device
   is ((Matrix => GPU.Rows_Of (R.Matrix, Natural (Pos), 1)));

   --  Engine.Forward's kernels on one position's row, typed by shape as
   --  Engine's are, so that a call with the wrong matrices doesn't compile
   --  (scripts/check.ps1, piece "shapes").

   procedure Embed
     (X : T.Dim_Rows_Device; Embedding : T.Vocab_Dim_Device;
      Space : GPU.Workspace) is
   begin
      GPU.Embed_Rows (X.Matrix, Embedding.Matrix, 1, Space);
   end Embed;

   procedure RMS_Norm
     (O, X : T.Dim_Rows_Device; Weight : T.Dim_Device;
      Space : GPU.Workspace) is
   begin
      GPU.RMS_Norm_Rows (O.Matrix, X.Matrix, Weight.Matrix, 1, Space);
   end RMS_Norm;

   --  run.c's matmul of one row, one instance a weight shape.
   generic
      type Out_Row is private;
      type In_Row is private;
      type Weight is private;
      with function Out_Of (X : Out_Row) return GPU.Device_Matrix;
      with function In_Of (X : In_Row) return GPU.Device_Matrix;
      with function Weight_Of (X : Weight) return GPU.Device_Matrix;
   procedure Row_Matmul
     (Xout : Out_Row; X : In_Row; W : Weight; Space : GPU.Workspace);

   procedure Row_Matmul
     (Xout : Out_Row; X : In_Row; W : Weight; Space : GPU.Workspace) is
   begin
      GPU.Matmul_Rows (Out_Of (Xout), In_Of (X), Weight_Of (W), 1, Space);
   end Row_Matmul;

   procedure Matmul is new Row_Matmul                  --  Wq, Wo
     (T.Dim_Rows_Device, T.Dim_Rows_Device, T.Dim_Dim_Device, M, M, M);
   procedure Matmul is new Row_Matmul                  --  Wk, Wv
     (T.KV_Rows_Device, T.Dim_Rows_Device, T.KV_Dim_Device, M, M, M);
   procedure Matmul is new Row_Matmul                  --  W1, W3
     (T.Hidden_Rows_Device, T.Dim_Rows_Device, T.Hidden_Dim_Device,
      M, M, M);
   procedure Matmul is new Row_Matmul                  --  W2
     (T.Dim_Rows_Device, T.Hidden_Rows_Device, T.Dim_Hidden_Device,
      M, M, M);
   procedure Matmul is new Row_Matmul                  --  the classifier
     (T.Vocab_Rows_Device, T.Dim_Rows_Device, T.Vocab_Dim_Device, M, M, M);

   procedure Rope
     (Q : T.Dim_Rows_Device; K : T.KV_Rows_Device; Table : T.Rope_Device;
      Space : GPU.Workspace) is
   begin
      GPU.Rope_Rows
        (Q.Matrix, K.Matrix, Table.Matrix, Head_Size, 1, False, Space);
   end Rope;

   procedure Attention
     (Xb : T.Dim_Rows_Device; Att : T.Att_Rows_Device; Q : T.Dim_Rows_Device;
      Keys, Values : T.KV_Rows_Device; Pos : Position;
      Space : GPU.Workspace) is
   begin
      GPU.Attention_Rows
        (Xb.Matrix, Att.Matrix, Q.Matrix, Keys.Matrix, Values.Matrix,
         Head_Size, 1, Space, First => Natural (Pos));
   end Attention;

   procedure Add (Into, A, B : T.Dim_Rows_Device; Space : GPU.Workspace) is
   begin
      GPU.Add_Rows (Into.Matrix, A.Matrix, B.Matrix, 1, Space);
   end Add;

   procedure SwiGLU (H, Hb, Hb2 : T.Hidden_Rows_Device; Space : GPU.Workspace)
   is
   begin
      GPU.SwiGLU_Rows (H.Matrix, Hb.Matrix, Hb2.Matrix, 1, Space);
   end SwiGLU;

   procedure Allocate (St : out Run_State) is
   begin
      GPU.Create (St.Space);  --  exact matmuls until set otherwise
      GPU.Allocate_Zero (St.X.Matrix, 1, Dim);
      GPU.Allocate_Zero (St.Xb.Matrix, 1, Dim);
      GPU.Allocate_Zero (St.Xb2.Matrix, 1, Dim);
      GPU.Allocate_Zero (St.Q.Matrix, 1, Dim);
      GPU.Allocate_Zero (St.Hb.Matrix, 1, Hidden);
      GPU.Allocate_Zero (St.Hb2.Matrix, 1, Hidden);
      GPU.Allocate_Zero (St.H.Matrix, 1, Hidden);
      GPU.Allocate_Zero (St.Att.Matrix, 1, Att_Width);
      GPU.Allocate_Zero (St.Device_Logits.Matrix, 1, Vocab);
      for L in Layer_Index loop
         GPU.Allocate_Zero (St.Keys (L).Matrix, Positions, KV);
         GPU.Allocate_Zero (St.Values (L).Matrix, Positions, KV);
      end loop;
      St.Logits := new Vocab_Vector;
      for V of St.Logits.all loop
         V := 0.0;
      end loop;
   end Allocate;

   --  Engine.Forward's statements, each a kernel on the GPU, in the same
   --  order; the in-place ones (the residual adds aside) write a buffer of
   --  their own instead, which gives the same bits.
   procedure Forward
     (D     : T.Device_Weights;
      St    : in out Run_State;
      Token : Vocab_Index;
      Pos   : Position)
   is
      Space : constant GPU.Workspace := St.Space;
      Id    : aliased constant Interfaces.Unsigned_32 :=
        Interfaces.Unsigned_32 (Token);
   begin
      --  The token's embedding row starts the residual stream.
      GPU.Upload_Tokens (Id'Address, 1, Space);
      Embed (St.X, D.Embedding, Space);

      for L in Layer_Index loop
         declare
            LD     : T.Device_Layer renames D.Layers (L);
            Keys   : T.KV_Rows_Device renames St.Keys (L);
            Values : T.KV_Rows_Device renames St.Values (L);
            --  This position's cache rows: k and v are computed into them.
            K      : constant T.KV_Rows_Device := Row (Keys, Pos);
            V      : constant T.KV_Rows_Device := Row (Values, Pos);
         begin
            --  Attention block: norm, project to q, k, v, rotate q and k,
            --  attend over cache rows 0 .. Pos.
            RMS_Norm (St.Xb, St.X, LD.RMS_Att, Space);
            Matmul (St.Q, St.Xb, LD.Wq, Space);
            Matmul (K, St.Xb, LD.Wk, Space);
            Matmul (V, St.Xb, LD.Wv, Space);
            Rope (St.Q, K, Row (D.Rope, Pos), Space);
            Attention (St.Xb, St.Att, St.Q, Keys, Values, Pos, Space);
            Matmul (St.Xb2, St.Xb, LD.Wo, Space);
            Add (St.X, St.X, St.Xb2, Space);

            --  FFN block: norm, gate and up projections, SwiGLU, down.
            RMS_Norm (St.Xb, St.X, LD.RMS_FFN, Space);
            Matmul (St.Hb, St.Xb, LD.W1, Space);
            Matmul (St.Hb2, St.Xb, LD.W3, Space);
            SwiGLU (St.H, St.Hb, St.Hb2, Space);
            Matmul (St.Xb, St.H, LD.W2, Space);
            Add (St.X, St.X, St.Xb, Space);
         end;
      end loop;

      RMS_Norm (St.Xb, St.X, D.RMS_Final, Space);
      Matmul (St.Device_Logits, St.Xb, D.Classifier, Space);
      --  Once the stream has run the kernels above, as a copy waits.
      GPU.Download (St.Logits.all'Address, St.Device_Logits.Matrix, Space);
   end Forward;

end Llamada.Device_Engine;
