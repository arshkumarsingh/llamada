with Ada.Characters.Handling;
with Ada.Strings.Fixed;
with Ada.Text_IO;
with Ada.Unchecked_Conversion;

with Llamada.Kernels;
with Llamada.Math;

package body Llamada.Diagnostics is

   use Ada.Text_IO;
   use Interfaces;
   use Llamada.Kernels;
   use Llamada.Model;

   function Bits is new Ada.Unchecked_Conversion (Real, Unsigned_32);

   function Trim (S : String) return String is
     (Ada.Strings.Fixed.Trim (S, Ada.Strings.Left));

   function Img (N : Long_Long_Integer) return String is
     (Trim (Long_Long_Integer'Image (N)));

   function Img (N : Integer) return String is
     (Img (Long_Long_Integer (N)));

   function Hex (U : Unsigned_32) return String is
      Hex_Digits : constant String := "0123456789ABCDEF";
      Result     : String (1 .. 8);
      V          : Unsigned_32 := U;
   begin
      for I in reverse Result'Range loop
         Result (I) := Hex_Digits (Natural (V and 16#F#) + 1);
         V := Shift_Right (V, 4);
      end loop;
      return Result;
   end Hex;

   function Name (T : Layer_Tensor) return String is
     (Ada.Characters.Handling.To_Lower (Layer_Tensor'Image (T)));

   type Fingerprint is record
      Empty : Boolean     := True;
      First : Unsigned_32 := 0;
      Last  : Unsigned_32 := 0;
      Sum   : Unsigned_64 := 0;  --  modular: wraps instead of overflowing
   end record;

   procedure Add (FP : in out Fingerprint; X : Real) is
      B : constant Unsigned_32 := Bits (X);
   begin
      if FP.Empty then
         FP.First := B;
         FP.Empty := False;
      end if;
      FP.Last := B;
      FP.Sum := FP.Sum + Unsigned_64 (B);
   end Add;

   procedure Add (FP : in out Fingerprint; V : Vector) is
   begin
      for X of V loop
         Add (FP, X);
      end loop;
   end Add;

   --  "for X of M" walks a 2-D array in row-major order, the file's order.
   procedure Add (FP : in out Fingerprint; M : Matrix) is
   begin
      for X of M loop
         Add (FP, X);
      end loop;
   end Add;

   procedure Put (Label : String; FP : Fingerprint) is
   begin
      Put_Line
        ("tensor " & Label
         & " first=" & Hex (FP.First)
         & " last=" & Hex (FP.Last)
         & " bitsum=" & Trim (Unsigned_64'Image (FP.Sum)));
   end Put;

   --  Every element's bits, eight per line, indexed from 0 whatever
   --  V'First is.  Same format as vec() in ref_dump.c.
   procedure Put_Vector (Label : String; V : Vector) is
      Start : Natural := 0;
   begin
      while Start < V'Length loop
         Put (Label & "[" & Img (Start) & "]");
         for K in Start .. Natural'Min (Start + 8, V'Length) - 1 loop
            Put (" " & Hex (Bits (V (V'First + K))));
         end loop;
         New_Line;
         Start := Start + 8;
      end loop;
   end Put_Vector;

   procedure Probe (Label : String; M : Matrix; Layer, Row, Col : Natural) is
   begin
      Put_Line
        ("probe " & Label
         & "[" & Img (Layer) & "][" & Img (Row) & "][" & Img (Col) & "]="
         & Hex (Bits (M (Row, Col))));
   end Probe;

   procedure Print_Summary
     (Path         : String;
      CP           : Llamada.Model.Checkpoint;
      Load_Seconds : Duration)
   is
      C      : Config renames CP.Cfg;
      Params : constant Long_Long_Integer := Parameter_Count (C);
   begin
      Put_Line ("checkpoint  " & Path);
      Put_Line
        ("shape       dim " & Img (C.Dim)
         & ", hidden " & Img (C.Hidden_Dim)
         & ", layers " & Img (C.N_Layers)
         & ", heads " & Img (C.N_Heads)
         & " (kv " & Img (C.N_KV_Heads) & ")"
         & ", head size " & Img (Head_Size (C)));
      Put_Line
        ("vocab       " & Img (C.Vocab_Size)
         & ", context " & Img (C.Seq_Len)
         & ", classifier "
         & (if C.Shared_Classifier then "shared with token embedding"
            else "separate"));
      Put_Line
        ("parameters  " & Img (Params)
         & " (" & Img (Params * 4 / 2**20) & " MiB as float32)");
      Put_Line
        ("loaded in   " & Img (Integer (Load_Seconds * 1000)) & " ms");
   end Print_Summary;

   procedure Dump_Weights (CP : Llamada.Model.Checkpoint) is
      C           : Config renames CP.Cfg;
      W           : Weights renames CP.W;
      Probe_Layer : constant Natural := (if C.N_Layers > 1 then 1 else 0);
      Embedding   : Fingerprint;
      Final_Norm  : Fingerprint;
      Classifier  : Fingerprint;
   begin
      Put_Line
        ("config dim=" & Img (C.Dim)
         & " hidden_dim=" & Img (C.Hidden_Dim)
         & " n_layers=" & Img (C.N_Layers)
         & " n_heads=" & Img (C.N_Heads)
         & " n_kv_heads=" & Img (C.N_KV_Heads)
         & " vocab_size=" & Img (C.Vocab_Size)
         & " seq_len=" & Img (C.Seq_Len)
         & " shared=" & (if C.Shared_Classifier then "1" else "0"));

      Add (Embedding, W.Token_Embedding.all);
      Put ("token_embedding", Embedding);

      --  Per-layer tensors are fingerprinted across all layers at once,
      --  the way they sit contiguously in the file.
      for T of File_Order loop
         declare
            FP : Fingerprint;
         begin
            for LW of W.Layers.all loop
               if T in Norm_Tensor then
                  Add (FP, Norm (LW, T).all);
               else
                  Add (FP, Weight (LW, T).all);
               end if;
            end loop;
            Put (Name (T), FP);
         end;
      end loop;

      Add (Final_Norm, W.RMS_Final.all);
      Put ("rms_final", Final_Norm);
      Add (Classifier, W.Classifier.all);
      Put ("wcls", Classifier);

      Probe ("token_embedding", W.Token_Embedding.all, 0, 1, 0);
      Probe ("token_embedding", W.Token_Embedding.all, 0, 0, 1);
      for T of File_Order loop
         if T in Matrix_Tensor then
            declare
               M : Matrix renames Weight (W.Layers (Probe_Layer), T).all;
            begin
               Probe (Name (T), M, Probe_Layer, 1, 0);
               Probe (Name (T), M, Probe_Layer, 0, 1);
            end;
         end if;
      end loop;
   end Dump_Weights;

   procedure Dump_Math (CP : Llamada.Model.Checkpoint) is
      D      : constant Positive := CP.Cfg.Dim;
      L0     : Layer_Weights renames CP.W.Layers (0);
      Input  : constant Vector_Access := new Vector (0 .. 3 * D - 1);
      Output : constant Vector_Access := new Vector (0 .. 3 * D - 1);
   begin
      --  Positive values spanning several magnitudes: an embedding row
      --  (~0.01-0.1), norm weights (~1-8) and a W1 row (~0.01).
      for K in 0 .. D - 1 loop
         Input (K)         := abs CP.W.Token_Embedding (1, K);
         Input (D + K)     := abs L0.RMS_Att (K);
         Input (2 * D + K) := abs L0.W1 (0, K);
      end loop;

      for K in Input'Range loop
         Output (K) := Llamada.Math.Sqrt (Input (K));
      end loop;
      Put_Vector ("sqrt", Output.all);
   end Dump_Math;

   procedure Dump_Kernels (CP : Llamada.Model.Checkpoint) is
      C  : Config renames CP.Cfg;
      W  : Weights renames CP.W;
      D  : constant Positive := C.Dim;
      LW : Layer_Weights renames
        W.Layers (if C.N_Layers > 1 then 1 else 0);

      type Token_List is array (Positive range <>) of Natural;

      X       : constant Vector_Access := new Vector (0 .. D - 1);
      Xb      : constant Vector_Access := new Vector (0 .. D - 1);
      Y       : constant Vector_Access := new Vector (0 .. D - 1);
      Q       : constant Vector_Access := new Vector (0 .. D - 1);
      Kv      : constant Vector_Access := new Vector (0 .. KV_Dim (C) - 1);
      Hb      : constant Vector_Access := new Vector (0 .. C.Hidden_Dim - 1);
      Xh      : constant Vector_Access := new Vector (0 .. C.Hidden_Dim - 1);
      Logits  : constant Vector_Access := new Vector (0 .. C.Vocab_Size - 1);
      Big_X   : constant Vector_Access := new Vector (0 .. D + 9);
      Big_Out : constant Vector_Access := new Vector (0 .. D + 11);
   begin
      for Token of Token_List'(1, C.Vocab_Size - 1) loop
         declare
            Tag : constant String := "tok" & Img (Token) & ".";
         begin
            for K in X'Range loop
               X (K) := W.Token_Embedding (Token, K);
            end loop;

            --  Each kernel is fed from the weights, which the weights
            --  check has already proven identical, so a failure names
            --  the kernel at fault.
            RMS_Norm (Xb.all, X.all, LW.RMS_Att.all);
            Put_Vector (Tag & "rmsnorm_att", Xb.all);

            Y.all := X.all;
            RMS_Norm (Y.all, W.RMS_Final.all);
            Put_Vector (Tag & "rmsnorm_final_inplace", Y.all);

            Matmul (Q.all, X.all, LW.Wq.all);
            Put_Vector (Tag & "matmul_wq", Q.all);
            Matmul (Kv.all, X.all, LW.Wk.all);
            Put_Vector (Tag & "matmul_wk", Kv.all);
            Matmul (Hb.all, X.all, LW.W1.all);
            Put_Vector (Tag & "matmul_w1", Hb.all);
            Matmul (Logits.all, X.all, W.Classifier.all);
            Put_Vector (Tag & "matmul_wcls", Logits.all);

            --  Chained, as in forward: the attention norm feeds Wq.
            Matmul (Q.all, Xb.all, LW.Wq.all);
            Put_Vector (Tag & "chain_wq", Q.all);

            --  Inputs and outputs as slices that do not start at 0.  Each
            --  must print the same bits as its plain case above.
            Big_X (5 .. 4 + D) := X.all;
            Matmul (Big_Out (7 .. 6 + D), Big_X (5 .. 4 + D), LW.Wq.all);
            Put_Vector (Tag & "slice_wq", Big_Out (7 .. 6 + D));
            RMS_Norm (Big_Out (7 .. 6 + D), Big_X (5 .. 4 + D),
                      LW.RMS_Att.all);
            Put_Vector (Tag & "slice_rmsnorm_att", Big_Out (7 .. 6 + D));
            RMS_Norm (Big_X (5 .. 4 + D), W.RMS_Final.all);
            Put_Vector
              (Tag & "slice_rmsnorm_final_inplace", Big_X (5 .. 4 + D));
         end;
      end loop;

      --  W2 takes Hidden_Dim inputs; use row 0 of W2 itself as the input.
      for K in Xh'Range loop
         Xh (K) := LW.W2 (0, K);
      end loop;
      Matmul (Y.all, Xh.all, LW.W2.all);
      Put_Vector ("matmul_w2", Y.all);
   end Dump_Kernels;

end Llamada.Diagnostics;
