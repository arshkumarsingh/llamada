with Llamada.Model;
with Llamada.Shapes;

--  One layer of forward () through the typed kernels of Llamada.Shapes,
--  for a model whose every dimension is 16 long.  It must compile.
--
--  scripts/check.ps1 (piece "shapes") then swaps single statements for
--  wrong ones, each of which must fail to compile on that line, by type:
--  with every length equal, no precondition could tell them apart.
procedure Shapes_Control is
   use type Llamada.Real;

   Cfg : constant Llamada.Model.Config :=
     (Dim => 16, Hidden_Dim => 16, N_Layers => 1, N_Heads => 1,
      N_KV_Heads => 1, Vocab_Size => 16, Seq_Len => 16,
      Shared_Classifier => True);

   package S is new Llamada.Shapes (Cfg);
   use S;

   HS : constant Positive := Llamada.Model.Head_Size (Cfg);
   P  : constant Position := 3;

   Att_W : constant Dim_Vector := (others => 1.0);
   Ffn_W : constant Dim_Vector := (others => 1.0);
   Wq    : constant Dim_Dim_Matrix := (Dim_Index => (Dim_Index => 0.5));
   Wo    : constant Dim_Dim_Matrix := (Dim_Index => (Dim_Index => 0.5));
   Wk    : constant KV_Dim_Matrix := (KV_Index => (Dim_Index => 0.5));
   Wv    : constant KV_Dim_Matrix := (KV_Index => (Dim_Index => 0.5));
   W1    : constant Hidden_Dim_Matrix :=
     (Hidden_Index => (Dim_Index => 0.5));
   W3    : constant Hidden_Dim_Matrix :=
     (Hidden_Index => (Dim_Index => 0.5));
   W2    : constant Dim_Hidden_Matrix :=
     (Dim_Index => (Hidden_Index => 0.5));
   Cls   : constant Vocab_Dim_Matrix := (Vocab_Index => (Dim_Index => 0.5));

   X      : Dim_Vector := (others => 1.0);
   Xb     : Dim_Vector;
   Xb2    : Dim_Vector;
   Q      : Dim_Vector;
   K      : KV_Vector;
   V      : KV_Vector;
   Hb     : Hidden_Vector;
   Hb2    : Hidden_Vector;
   Logits : Vocab_Vector;
   Att    : Att_Vector;
   Keys   : Cache_Matrix := (Position => (KV_Index => 0.0));
   Values : Cache_Matrix := (Position => (KV_Index => 0.0));
begin
   RMS_Norm (Xb, X, Att_W);
   Matmul (Q, Xb, Wq);
   Matmul (K, Xb, Wk);
   Matmul (V, Xb, Wv);
   Rope (Q, K, Natural (P), HS);
   for J in KV_Index loop
      Keys (P, J) := K (J);
      Values (P, J) := V (J);
   end loop;
   Attention (Xb, Att, Q, Keys, Values, Natural (P), HS);
   Matmul (Xb2, Xb, Wo);
   for J in Dim_Index loop
      X (J) := X (J) + Xb2 (J);
   end loop;

   RMS_Norm (Xb, X, Ffn_W);
   Matmul (Hb, Xb, W1);
   Matmul (Hb2, Xb, W3);
   SwiGLU (Hb, Hb2);
   Matmul (Xb, Hb, W2);
   for J in Dim_Index loop
      X (J) := X (J) + Xb (J);
   end loop;

   RMS_Norm (X, Ffn_W);
   Matmul (Logits, X, Cls);
   Softmax (Logits);
end Shapes_Control;
