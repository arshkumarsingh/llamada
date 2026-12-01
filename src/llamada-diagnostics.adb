with Ada.Characters.Handling;
with Ada.Strings.Fixed;
with Ada.Text_IO;
with Ada.Unchecked_Conversion;

package body Llamada.Diagnostics is

   use Ada.Text_IO;
   use Interfaces;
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

end Llamada.Diagnostics;
