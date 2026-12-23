with Ada.Characters.Handling;
with Ada.Real_Time;
with Ada.Strings.Fixed;
with Ada.Strings.Unbounded;
with Ada.Text_IO;
with Ada.Unchecked_Conversion;
with Interfaces.C;
with System.Machine_Code;
with System.Multiprocessors;

with Llamada.CUDA;
with Llamada.Device_Engine;
with Llamada.Generation;
with Llamada.Engine;
with Llamada.Kernels;
with Llamada.Math;
with Llamada.Parallel_For;
with Llamada.Sampling;
with Llamada.Sampling.Untyped;
with Llamada.Shapes;
with Llamada.Tokenizer;
with Llamada.Tokenizer.Hand_Built;
with Llamada.Training;

package body Llamada.Diagnostics is

   --  A bit dump must print any bit pattern, infinities and NaNs included:
   --  that is how a bad value gets seen.  Development builds' float
   --  validity checks (-gnatVa) would raise on reading one instead, so they
   --  are off in this harness.  The kernels it exercises keep theirs.
   pragma Validity_Checks (Off);

   use Ada.Text_IO;
   use Interfaces;
   use Llamada.Kernels;
   use Llamada.Model;

   function Bits is new Ada.Unchecked_Conversion (Real, Unsigned_32);
   function From_Bits is new Ada.Unchecked_Conversion (Unsigned_32, Real);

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

   function Hex (U : Unsigned_64) return String is
     (Hex (Unsigned_32 (Shift_Right (U, 32)))
      & Hex (Unsigned_32 (U and 16#FFFF_FFFF#)));

   --  The bytes of S as two hex digits each, "-" for none.
   function Hex_Bytes (S : String) return String is
      Result : String (1 .. 2 * S'Length);
   begin
      if S'Length = 0 then
         return "-";
      end if;
      for K in S'Range loop
         declare
            Two : constant String :=
              Hex (Unsigned_32 (Character'Pos (S (K))));
            J   : constant Positive := 2 * (K - S'First) + 1;
         begin
            Result (J .. J + 1) := Two (7 .. 8);
         end;
      end loop;
      return Result;
   end Hex_Bytes;

   --  An order-sensitive hash of every element's bits (FNV-1a over 32-bit
   --  words), the same as fnv() in ref_dump.c.
   generic
      type Index is range <>;
      type Array_Type is array (Index range <>) of Real;
   function Fnv_Of (V : Array_Type) return Unsigned_64;

   function Fnv_Of (V : Array_Type) return Unsigned_64 is
      H : Unsigned_64 := 16#CBF2_9CE4_8422_2325#;
   begin
      for X of V loop
         H := (H xor Unsigned_64 (Bits (X))) * 16#0000_0100_0000_01B3#;
      end loop;
      return H;
   end Fnv_Of;

   function Fnv is new Fnv_Of (Natural, Vector);

   --  A float in decimal, as Python's "%.8E" prints it ("1.23456789E+01"):
   --  9 significant digits, enough to give back every float's bits.
   package Real_IO is new Ada.Text_IO.Float_IO (Real);

   function Dec (V : Real) return String is
      Buffer : String (1 .. 24);
   begin
      Real_IO.Put (Buffer, V, Aft => 8, Exp => 3);
      return Trim (Buffer);
   end Dec;

   --  "case <name> length <n>", then the values in decimal, eight to a
   --  line, each line labelled with its first element's offset.
   generic
      type Index is range <>;
      type Array_Type is array (Index range <>) of Real;
   procedure Put_Case (Name : String; V : Array_Type);

   procedure Put_Case (Name : String; V : Array_Type) is
      use Ada.Strings.Unbounded;
      Line : Unbounded_String;
   begin
      Put_Line ("case " & Name & " length " & Img (Natural (V'Length)));
      for J in V'Range loop
         declare
            K : constant Natural := Natural (J - V'First);
         begin
            if K mod 8 = 0 then
               Line := To_Unbounded_String (Name & "[" & Img (K) & "]");
            end if;
            Append (Line, " " & Dec (V (J)));
            if K mod 8 = 7 or else J = V'Last then
               Put_Line (To_String (Line));
            end if;
         end;
      end loop;
   end Put_Case;

   --  The same hash, continued over several arrays in turn.
   Fnv_Basis : constant Unsigned_64 := 16#CBF2_9CE4_8422_2325#;

   generic
      type Index is range <>;
      type Array_Type is array (Index range <>) of Real;
   procedure Fnv_Add (H : in out Unsigned_64; V : Array_Type);

   procedure Fnv_Add (H : in out Unsigned_64; V : Array_Type) is
   begin
      for X of V loop
         H := (H xor Unsigned_64 (Bits (X))) * 16#0000_0100_0000_01B3#;
      end loop;
   end Fnv_Add;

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

   generic
      type Index is range <>;
      type Array_Type is array (Index range <>) of Real;
   procedure Add_Array (FP : in out Fingerprint; V : Array_Type);

   procedure Add_Array (FP : in out Fingerprint; V : Array_Type) is
   begin
      for X of V loop
         Add (FP, X);
      end loop;
   end Add_Array;

   generic
      type Row_Index is range <>;
      type Col_Index is range <>;
      type Matrix_Type is
        array (Row_Index range <>, Col_Index range <>) of Real;
   procedure Add_Matrix (FP : in out Fingerprint; M : Matrix_Type);

   procedure Add_Matrix (FP : in out Fingerprint; M : Matrix_Type) is
   begin
      for X of M loop
         Add (FP, X);
      end loop;
   end Add_Matrix;

   procedure Put (Label : String; FP : Fingerprint) is
   begin
      Put_Line
        ("tensor " & Label
         & " first=" & Hex (FP.First)
         & " last=" & Hex (FP.Last)
         & " bitsum=" & Trim (Unsigned_64'Image (FP.Sum)));
   end Put;

   type Natural_List is array (Positive range <>) of Natural;

   --  Every element's bits, eight per line, indexed from 0 whatever
   --  V'First is.  Same format as vec() in ref_dump.c.  Generic, for the
   --  typed arrays of Llamada.Shapes too.
   generic
      type Index is range <>;
      type Array_Type is array (Index range <>) of Real;
   procedure Put_Array (Label : String; V : Array_Type);

   procedure Put_Array (Label : String; V : Array_Type) is
      Start : Natural := 0;
   begin
      while Start < V'Length loop
         Put (Label & "[" & Img (Start) & "]");
         for K in Start .. Natural'Min (Start + 8, V'Length) - 1 loop
            Put (" " & Hex (Bits (V (V'First + Index'Base (K)))));
         end loop;
         New_Line;
         Start := Start + 8;
      end loop;
   end Put_Array;

   procedure Put_Vector is new Put_Array (Natural, Vector);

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

   --  The same fingerprints through the typed loader, Llamada.Engine.Load,
   --  named tensor by named tensor: unlike a shape, a swap of two fields
   --  of one type (Wk and Wv, W1 and W3) would compile.
   procedure Typed_Weights (Path : String; C : Config) is
      package Shape is new Llamada.Shapes (C);
      package Engine is new Llamada.Engine (Shape);
      use Shape;
      use type Engine.Vocab_Dim_Ref;

      procedure Add_Dim is new Add_Array (Dim_Index, Dim_Array);
      procedure Add_DD is new Add_Matrix
        (Dim_Index, Dim_Index, Dim_Dim_Matrix);
      procedure Add_KD is new Add_Matrix (KV_Index, Dim_Index, KV_Dim_Matrix);
      procedure Add_HD is new Add_Matrix
        (Hidden_Index, Dim_Index, Hidden_Dim_Matrix);
      procedure Add_DH is new Add_Matrix
        (Dim_Index, Hidden_Index, Dim_Hidden_Matrix);
      procedure Add_VD is new Add_Matrix
        (Vocab_Index, Dim_Index, Vocab_Dim_Matrix);

      W          : Engine.Weights;
      Embedding  : Fingerprint;
      Final_Norm : Fingerprint;
      Classifier : Fingerprint;
   begin
      Engine.Load (Path, W);
      Put_Line
        ("typed shared="
         & (if W.Classifier = W.Token_Embedding then "1" else "0"));
      Add_VD (Embedding, W.Token_Embedding.all);
      Put ("typed_token_embedding", Embedding);
      for T of File_Order loop
         declare
            FP : Fingerprint;
         begin
            for L in Layer_Index loop
               declare
                  LW : Engine.Layer_Weights renames W.Layers (L);
               begin
                  case T is
                     when RMS_Att => Add_Dim (FP, LW.RMS_Att.all);
                     when RMS_FFN => Add_Dim (FP, LW.RMS_FFN.all);
                     when Wq      => Add_DD (FP, LW.Wq.all);
                     when Wk      => Add_KD (FP, LW.Wk.all);
                     when Wv      => Add_KD (FP, LW.Wv.all);
                     when Wo      => Add_DD (FP, LW.Wo.all);
                     when W1      => Add_HD (FP, LW.W1.all);
                     when W2      => Add_DH (FP, LW.W2.all);
                     when W3      => Add_HD (FP, LW.W3.all);
                  end case;
               end;
            end loop;
            Put ("typed_" & Name (T), FP);
         end;
      end loop;
      Add_Dim (Final_Norm, W.RMS_Final.all);
      Put ("typed_rms_final", Final_Norm);
      Add_VD (Classifier, W.Classifier.all);
      Put ("typed_wcls", Classifier);
   end Typed_Weights;

   procedure Dump_Weights (Path : String; CP : Llamada.Model.Checkpoint) is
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

      Typed_Weights (Path, C);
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

      --  The other functions take inputs built from integers by exact
      --  operations (dividing by powers of two), identical on both sides.

      --  exp over [-32, 32) in steps of 1/64: softmax's x - max <= 0 and
      --  SwiGLU's -x of either sign.
      declare
         R : constant Vector_Access := new Vector (0 .. 4095);
      begin
         for K in R'Range loop
            R (K) := Llamada.Math.Exp (Real (K - 2048) / 64.0);
         end loop;
         Put_Vector ("exp", R.all);
      end;

      --  exp over [80, 128) in steps of 1/16, across the overflow to
      --  infinity at about 88.72, where SwiGLU's exp (-x) can land.
      declare
         R : constant Vector_Access := new Vector (0 .. 767);
      begin
         for K in R'Range loop
            R (K) := Llamada.Math.Exp (Real (1280 + K) / 16.0);
         end loop;
         Put_Vector ("exp_edge", R.all);
      end;

      --  Sigmoid over [-128, 128) in steps of 1/4, through the overflow
      --  of exp (-x) below about -88.72 (C: 1.0f / (1.0f + expf(-x))).
      declare
         R : constant Vector_Access := new Vector (0 .. 1023);
      begin
         for K in R'Range loop
            R (K) := Llamada.Math.Sigmoid (Real (K - 512) / 4.0);
         end loop;
         Put_Vector ("sigmoid", R.all);
      end;

      --  pow as RoPE uses it, 10000 ** (hd / hs), for head sizes 32, 48,
      --  64 and 128 (the stories15M/42M/110M family and larger).
      declare
         R : constant Vector_Access := new Vector (0 .. 135);
         N : Natural := 0;
      begin
         for HS of Natural_List'(32, 48, 64, 128) loop
            for HD in 0 .. HS / 2 - 1 loop
               R (N) :=
                 Llamada.Math.Pow (10_000.0, Real (2 * HD) / Real (HS));
               N := N + 1;
            end loop;
         end loop;
         Put_Vector ("pow", R (0 .. N - 1));
      end;

      --  cos and sin on three grids: tiny angles k / 2**20 and small ones
      --  k / 2**14 (512 each, around where cos first drops below 1.0),
      --  then k / 16 up to 256, the range of RoPE's pos * freq.
      declare
         A : constant Vector_Access := new Vector (0 .. 5119);
         R : constant Vector_Access := new Vector (0 .. 5119);
      begin
         for K in 0 .. 511 loop
            A (K)       := Real (K) / 1_048_576.0;
            A (512 + K) := Real (K) / 16_384.0;
         end loop;
         for K in 0 .. 4095 loop
            A (1024 + K) := Real (K) / 16.0;
         end loop;

         for K in A'Range loop
            R (K) := Llamada.Math.Cos (A (K));
         end loop;
         Put_Vector ("cos", R.all);

         for K in A'Range loop
            R (K) := Llamada.Math.Sin (A (K));
         end loop;
         Put_Vector ("sin", R.all);
      end;

      --  To_Real against C's (float) conversion of a double, on doubles
      --  it can represent: ties to even, FLT_MAX, the largest double that
      --  still rounds to FLT_MAX, subnormals, underflow.  Beyond that C
      --  gives infinity and To_Real FLT_MAX, by design.
      declare
         use type Interfaces.C.double;
         Dbl : constant array (0 .. 13) of Interfaces.C.double :=
           (1.0, 1.0 + 2.0 ** (-24), 1.0 + 3.0 * 2.0 ** (-24), 0.1, 0.9,
            1.0 / 3.0, (2.0 - 2.0 ** (-23)) * 2.0 ** 127,
            2.0 ** 128 - 2.0 ** 103 - 2.0 ** 102,
            2.0 ** (-149), 2.0 ** (-150), 1.5 * 2.0 ** (-150), 1.0E-46, -0.9,
            -(2.0 - 2.0 ** (-23)) * 2.0 ** 127);
         R   : Vector (0 .. 13);
      begin
         for K in Dbl'Range loop
            R (K) := Llamada.Math.To_Real (Dbl (K));
         end loop;
         Put_Vector ("to_real", R);
      end;

      --  Quotient_Is_Finite around the overflow point, from bit patterns:
      --  1.0 for finite.
      declare
         QX : constant array (0 .. 8) of Unsigned_32 :=
           (16#7F7F_FFFF#, 16#7F7F_FFFF#, 16#7F7F_FFFF#, 16#3F80_0000#,
            16#3F80_0000#, 16#FF7F_FFFF#, 16#0000_0000#, 16#41A0_0000#,
            16#C040_0000#);
         QY : constant array (0 .. 8) of Unsigned_32 :=
           (16#3F80_0000#, 16#3F7F_FFFF#, 16#3F00_0000#, 16#0040_0000#,
            16#0020_0000#, 16#3F00_0000#, 16#0000_0001#, 16#0001_16C2#,
            16#006C_E3EE#);
         R  : Vector (0 .. 8);
      begin
         for K in QX'Range loop
            R (K) :=
              (if Llamada.Math.Quotient_Is_Finite
                    (From_Bits (QX (K)), From_Bits (QY (K)))
               then 1.0 else 0.0);
         end loop;
         Put_Vector ("quotient_finite", R);
      end;

      --  Math.Rope_Angle for head sizes 32, 48, 64 and 128 and positions
      --  1, 7, 255 and 4095, against run.c's own expressions.
      declare
         R : Vector (0 .. 543);
         N : Natural := 0;
      begin
         for Size of Natural_List'(32, 48, 64, 128) loop
            for HD in 0 .. Size / 2 - 1 loop
               for P of Natural_List'(1, 7, 255, 4095) loop
                  R (N) := Llamada.Math.Rope_Angle (P, 2 * HD, Size);
                  N := N + 1;
               end loop;
            end loop;
         end loop;
         Put_Vector ("rope_angle", R (0 .. N - 1));
      end;

      --  Math.Log, the loss's logf, on float bit patterns: [1, 32768) in
      --  steps of 30720 patterns, the 256 floats from 1.0 up and the 256
      --  below it, and (0, 1) from the smallest normal float in steps of
      --  16#3F0000#.
      declare
         R : constant Vector_Access := new Vector (0 .. 4863);
         N : Natural := 0;

         procedure Add (U : Unsigned_32) is
         begin
            R (N) := Llamada.Math.Log (From_Bits (U));
            N := N + 1;
         end Add;
      begin
         for K in 0 .. 4095 loop
            Add (16#3F80_0000# + Unsigned_32 (K) * 30720);
         end loop;
         for K in 0 .. 255 loop
            Add (16#3F80_0000# + Unsigned_32 (K));
         end loop;
         for K in 0 .. 255 loop
            Add (16#3F7F_FFFF# - Unsigned_32 (K));
         end loop;
         for K in 0 .. 255 loop
            Add (16#0080_0000# + Unsigned_32 (K) * 16#3F_0000#);
         end loop;
         Put_Vector ("log", R.all);
      end;

      --  Math.Long_Pow and Long_Cos, in double, for the optimizer: beta **
      --  step for four betas and ten steps, then (1 - 0.95 ** step) ** 0.5
      --  for the same steps; cos (pi * ratio) for ratios k / 4096 in
      --  [0, 1], as train.py's schedule takes it.
      declare
         type Long_Array is array (Natural range <>) of Long_Float;
         type Long_Array_Access is access Long_Array;
         function Bits64 is new Ada.Unchecked_Conversion
           (Long_Float, Unsigned_64);

         procedure Put_Long (Label : String; V : Long_Array) is
         begin
            for Start in 0 .. (V'Length - 1) / 8 loop
               Put (Label & "[" & Img (Start * 8) & "]");
               for K in Start * 8 .. Natural'Min (Start * 8 + 8, V'Length) - 1
               loop
                  Put (" " & Hex (Bits64 (V (V'First + K))));
               end loop;
               New_Line;
            end loop;
         end Put_Long;

         Betas : constant array (1 .. 4) of Long_Float :=
           (0.9, 0.95, 0.99, 0.999);
         Steps : constant array (1 .. 10) of Long_Float :=
           (1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0);
         D     : constant Long_Array_Access := new Long_Array (0 .. 4096);
         N     : Natural := 0;
      begin
         for B of Betas loop
            for S of Steps loop
               D (N) := Llamada.Math.Long_Pow (B, S);
               N := N + 1;
            end loop;
         end loop;
         for S of Steps loop
            D (N) := Llamada.Math.Long_Pow
              (1.0 - Llamada.Math.Long_Pow (0.95, S), 0.5);
            N := N + 1;
         end loop;
         Put_Long ("long_pow", D (0 .. N - 1));
         for K in 0 .. 4096 loop
            D (K) := Llamada.Math.Long_Cos
              (3.14159265358979323846 * (Long_Float (K) / 4096.0));
         end loop;
         Put_Long ("long_cos", D.all);
         --  sqrt in double, for clipping's norm, on k ** 3 / 7.
         for K in 0 .. 1023 loop
            D (K) := Llamada.Math.Long_Sqrt
              (Long_Float (K) * Long_Float (K) * Long_Float (K) / 7.0);
         end loop;
         Put_Long ("long_sqrt", D (0 .. 1023));
      end;
   end Dump_Math;

   --  The kernels through Llamada.Shapes' typed instances for Cfg, at the
   --  last position and through the last head: with Full (Cfg is the
   --  checkpoint's own), every kernel; otherwise (another key/value width)
   --  RoPE and attention.  Inputs as in Dump_Kernels: Row is the last
   --  token's embedding row, the caches' first KV_Dim (Cfg) columns are
   --  used, and weights come from layer 1.  Typed arrays are filled
   --  element by element, on the heap.
   procedure Typed_Kernels
     (CP     : Llamada.Model.Checkpoint;
      Cfg    : Config;
      Prefix : String;
      Row    : Vector;
      Keys   : Matrix;
      Values : Matrix;
      Full   : Boolean)
   is
      package S is new Llamada.Shapes (Cfg);
      use S;

      procedure Put_Dim is new Put_Array (Dim_Index, Dim_Array);
      procedure Put_KV is new Put_Array (KV_Index, KV_Array);
      procedure Put_Hidden is new Put_Array (Hidden_Index, Hidden_Array);
      procedure Put_Vocab is new Put_Array (Vocab_Index, Vocab_Array);
      procedure Put_Att is new Put_Array (Att_Index, Att_Array);

      type Dim_Ref is access Dim_Vector;
      type KV_Ref is access KV_Vector;
      type Hidden_Ref is access Hidden_Vector;
      type Vocab_Ref is access Vocab_Vector;
      type Att_Ref is access Att_Vector;
      type Cache_Ref is access Cache_Matrix;

      LW   : Layer_Weights renames
        CP.W.Layers (if CP.Cfg.N_Layers > 1 then 1 else 0);
      HS   : constant Positive := S.Head_Size;
      Last : constant Natural := Cfg.Seq_Len - 1;

      X  : constant Dim_Ref := new Dim_Vector;
      Xb : constant Dim_Ref := new Dim_Vector;
      Q  : constant Dim_Ref := new Dim_Vector;
      K  : constant KV_Ref := new KV_Vector;
      A  : constant Att_Ref := new Att_Vector;
      KC : constant Cache_Ref := new Cache_Matrix (Position, KV_Index);
      VC : constant Cache_Ref := new Cache_Matrix (Position, KV_Index);

      Last_Head : constant Att_Index'Base :=
        Att_Index'Base ((Cfg.N_Heads - 1) * Cfg.Seq_Len);
   begin
      for I in Dim_Index loop
         X (I) := Row (Row'First + Natural (I));
      end loop;
      for P in Position loop
         for J in KV_Index loop
            KC (P, J) := Keys (Natural (P), Natural (J));
            VC (P, J) := Values (Natural (P), Natural (J));
         end loop;
      end loop;

      if Full then
         declare
            type DD_Ref is access Dim_Dim_Matrix;
            type KD_Ref is access KV_Dim_Matrix;
            type HD_Ref is access Hidden_Dim_Matrix;
            type DH_Ref is access Dim_Hidden_Matrix;
            type VD_Ref is access Vocab_Dim_Matrix;

            Y      : constant Dim_Ref := new Dim_Vector;
            Att_W  : constant Dim_Ref := new Dim_Vector;
            Fin_W  : constant Dim_Ref := new Dim_Vector;
            Hb     : constant Hidden_Ref := new Hidden_Vector;
            Hb2    : constant Hidden_Ref := new Hidden_Vector;
            Logits : constant Vocab_Ref := new Vocab_Vector;
            Wq     : constant DD_Ref :=
              new Dim_Dim_Matrix (Dim_Index, Dim_Index);
            Wk     : constant KD_Ref :=
              new KV_Dim_Matrix (KV_Index, Dim_Index);
            W1     : constant HD_Ref :=
              new Hidden_Dim_Matrix (Hidden_Index, Dim_Index);
            W3     : constant HD_Ref :=
              new Hidden_Dim_Matrix (Hidden_Index, Dim_Index);
            W2     : constant DH_Ref :=
              new Dim_Hidden_Matrix (Dim_Index, Hidden_Index);
            Cls    : constant VD_Ref :=
              new Vocab_Dim_Matrix (Vocab_Index, Dim_Index);
         begin
            for I in Dim_Index loop
               Att_W (I) := LW.RMS_Att (Natural (I));
               Fin_W (I) := CP.W.RMS_Final (Natural (I));
               for J in Dim_Index loop
                  Wq (I, J) := LW.Wq (Natural (I), Natural (J));
               end loop;
               for J in Hidden_Index loop
                  W2 (I, J) := LW.W2 (Natural (I), Natural (J));
               end loop;
            end loop;
            for I in KV_Index loop
               for J in Dim_Index loop
                  Wk (I, J) := LW.Wk (Natural (I), Natural (J));
               end loop;
            end loop;
            for I in Hidden_Index loop
               for J in Dim_Index loop
                  W1 (I, J) := LW.W1 (Natural (I), Natural (J));
                  W3 (I, J) := LW.W3 (Natural (I), Natural (J));
               end loop;
            end loop;
            for I in Vocab_Index loop
               for J in Dim_Index loop
                  Cls (I, J) := CP.W.Classifier (Natural (I), Natural (J));
               end loop;
            end loop;

            RMS_Norm (Xb.all, X.all, Att_W.all);
            Put_Dim (Prefix & "rmsnorm_att", Xb.all);
            Y.all := X.all;
            RMS_Norm (Y.all, Fin_W.all);
            Put_Dim (Prefix & "rmsnorm_final_inplace", Y.all);
            Matmul (Q.all, Xb.all, Wq.all);
            Put_Dim (Prefix & "matmul_wq", Q.all);
            Matmul (K.all, Xb.all, Wk.all);
            Put_KV (Prefix & "matmul_wk", K.all);
            Rope (Q.all, K.all, Last, HS);
            Put_Dim (Prefix & "rope_q", Q.all);
            Put_KV (Prefix & "rope_k", K.all);
            Matmul (Hb.all, Xb.all, W1.all);
            Matmul (Hb2.all, Xb.all, W3.all);
            SwiGLU (Hb.all, Hb2.all);
            Put_Hidden (Prefix & "swiglu", Hb.all);
            Matmul (Y.all, Hb.all, W2.all);
            Put_Dim (Prefix & "matmul_w2", Y.all);
            Matmul (Logits.all, X.all, Cls.all);
            Put_Vocab (Prefix & "matmul_wcls", Logits.all);
            Softmax (Logits.all);
            Put_Vocab (Prefix & "softmax_logits", Logits.all);
         end;
      else
         Q.all := X.all;
         for J in KV_Index loop
            K (J) := CP.W.Token_Embedding (2, Natural (J));
         end loop;
         Rope (Q.all, K.all, Last, HS);
         Put_Dim (Prefix & "rope_q", Q.all);
         Put_KV (Prefix & "rope_k", K.all);
      end if;

      for I in Dim_Index loop
         Q (I) := X (I) * 16.0;
      end loop;
      Attention (Xb.all, A.all, Q.all, KC.all, VC.all, Last, HS);
      Put_Dim (Prefix & "attn_out", Xb.all);
      Put_Att (Prefix & "attn_w.last_head",
               A (Last_Head .. Last_Head + Att_Index'Base (Cfg.Seq_Len - 1)));
   end Typed_Kernels;

   procedure Dump_Kernels (CP : Llamada.Model.Checkpoint) is
      C  : Config renames CP.Cfg;
      W  : Weights renames CP.W;
      D  : constant Positive := C.Dim;
      LW : Layer_Weights renames
        W.Layers (if C.N_Layers > 1 then 1 else 0);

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
      Hb2     : constant Vector_Access := new Vector (0 .. C.Hidden_Dim - 1);

      Seq     : constant Positive := C.Seq_Len;
      HS      : constant Positive := Head_Size (C);
      Keys    : constant Matrix_Access :=
        new Matrix (0 .. Seq - 1, 0 .. KV_Dim (C) - 1);
      Values  : constant Matrix_Access :=
        new Matrix (0 .. Seq - 1, 0 .. KV_Dim (C) - 1);
      Att     : constant Vector_Access :=
        new Vector (0 .. C.N_Heads * Seq - 1);
   begin
      --  Key and value caches from embedding rows: keys from row 100 + t
      --  times 16 (exact), values from row 1000 + t.
      for T in 0 .. Seq - 1 loop
         for K in 0 .. KV_Dim (C) - 1 loop
            Keys (T, K) :=
              W.Token_Embedding ((100 + T) mod C.Vocab_Size, K) * 16.0;
            Values (T, K) :=
              W.Token_Embedding ((1000 + T) mod C.Vocab_Size, K);
         end loop;
      end loop;

      for Token of Natural_List'(1, C.Vocab_Size - 1) loop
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

            --  Softmax over the row scaled by 256 (exact): scores spread
            --  over a wide range, like attention scores.
            for K in X'Range loop
               Y (K) := X (K) * 256.0;
            end loop;
            Softmax (Y.all);
            Put_Vector (Tag & "softmax_row", Y.all);

            --  One score, as at position 0, on a slice not at index 0.
            --  Must give exactly 1.0.
            Big_X (5) := X (0);
            Softmax (Big_X (5 .. 5));
            Put_Vector (Tag & "softmax_one", Big_X (5 .. 5));

            --  Chained, as in sampling: softmax over the logits above.
            Softmax (Logits.all);
            Put_Vector (Tag & "chain_softmax_logits", Logits.all);

            --  RoPE at several positions, each from fresh inputs: Q is
            --  the row, K the first KV_Dim values of embedding row 2.
            for Pos of Natural_List'(0, 1, 2, 3, 100, C.Seq_Len - 1) loop
               Q.all := X.all;
               for K in Kv'Range loop
                  Kv (K) := W.Token_Embedding (2, K);
               end loop;
               Rope (Q.all, Kv.all, Pos, Head_Size (C));
               Put_Vector (Tag & "rope_q.p" & Img (Pos), Q.all);
               Put_Vector (Tag & "rope_k.p" & Img (Pos), Kv.all);
            end loop;

            --  Softmax and RoPE on slices away from index 0, as attention
            --  will call them.  Each must equal its plain case above
            --  (softmax_row, rope_q.p2 and rope_k.p2).
            for K in X'Range loop
               Big_X (5 + K) := X (K) * 256.0;
            end loop;
            Softmax (Big_X (5 .. 4 + D));
            Put_Vector (Tag & "slice_softmax_row", Big_X (5 .. 4 + D));

            Big_X (5 .. 4 + D) := X.all;
            for K in 0 .. KV_Dim (C) - 1 loop
               Big_Out (7 + K) := W.Token_Embedding (2, K);
            end loop;
            Rope (Big_X (5 .. 4 + D), Big_Out (7 .. 6 + KV_Dim (C)),
                  2, Head_Size (C));
            Put_Vector (Tag & "slice_rope_q.p2", Big_X (5 .. 4 + D));
            Put_Vector
              (Tag & "slice_rope_k.p2", Big_Out (7 .. 6 + KV_Dim (C)));

            --  Attention at several positions, Q the row times 16.  Prints
            --  the output and each head's softmaxed weights.
            for K in X'Range loop
               Q (K) := X (K) * 16.0;
            end loop;
            for Pos of Natural_List'(0, 1, 7, Seq - 1) loop
               Attention
                 (Xb.all, Att.all, Q.all, Keys.all, Values.all, Pos, HS);
               Put_Vector (Tag & "attn_out.p" & Img (Pos), Xb.all);
               for H in 0 .. C.N_Heads - 1 loop
                  Put_Vector
                    (Tag & "attn_w.p" & Img (Pos) & ".h" & Img (H),
                     Att (H * Seq .. H * Seq + Pos));
               end loop;
            end loop;

            --  SwiGLU chained as in forward: gate W1 x, up W3 x.
            Matmul (Hb.all, X.all, LW.W1.all);
            Matmul (Hb2.all, X.all, LW.W3.all);
            SwiGLU (Hb.all, Hb2.all);
            Put_Vector (Tag & "chain_swiglu", Hb.all);
         end;
      end loop;

      --  W2 takes Hidden_Dim inputs; use row 0 of W2 itself as the input.
      for K in Xh'Range loop
         Xh (K) := LW.W2 (0, K);
      end loop;
      Matmul (Y.all, Xh.all, LW.W2.all);
      Put_Vector ("matmul_w2", Y.all);

      --  Softmax at vocabulary size: embedding column 0, times 64.
      for T in Logits'Range loop
         Logits (T) := W.Token_Embedding (T, 0) * 64.0;
      end loop;
      Softmax (Logits.all);
      Put_Vector ("softmax_vocab", Logits.all);

      --  RoPE with fewer key heads than query heads (multi-query): K
      --  covers two heads, so the rest of Q is rotated alone.  X still
      --  holds the last token's row.
      if C.N_Heads >= 2 then
         declare
            K2 : constant Vector_Access :=
              new Vector (0 .. 2 * Head_Size (C) - 1);
         begin
            Q.all := X.all;
            for K in K2'Range loop
               K2 (K) := W.Token_Embedding (2, K);
            end loop;
            Rope (Q.all, K2.all, 7, Head_Size (C));
            Put_Vector ("rope_mqa_q.p7", Q.all);
            Put_Vector ("rope_mqa_k.p7", K2.all);
         end;
      end if;

      --  SwiGLU fed from the weights: gate is W2 row 0 times 256 (exact,
      --  about +-25), up is W2 row 1.
      for K in Hb'Range loop
         Hb (K) := LW.W2 (0, K) * 256.0;
         Hb2 (K) := LW.W2 (1, K);
      end loop;
      SwiGLU (Hb.all, Hb2.all);
      Put_Vector ("swiglu", Hb.all);

      --  The same SwiGLU on slices away from index 0; must equal swiglu.
      declare
         H     : constant Positive := C.Hidden_Dim;
         Gate  : constant Vector_Access := new Vector (0 .. H + 9);
         Up    : constant Vector_Access := new Vector (0 .. H + 9);
      begin
         for K in 0 .. H - 1 loop
            Gate (5 + K) := LW.W2 (0, K) * 256.0;
            Up (3 + K) := LW.W2 (1, K);
         end loop;
         SwiGLU (Gate (5 .. 4 + H), Up (3 .. 2 + H));
         Put_Vector ("slice_swiglu", Gate (5 .. 4 + H));
      end;

      --  SwiGLU over [-128, 128) in steps of 1/4 with up = 1, so the
      --  output is silu itself.  Below about -88.72, exp (-x) overflows to
      --  infinity and C's result becomes x * (1 / (1 + inf)) = -0.0.
      declare
         Gate : constant Vector_Access := new Vector (0 .. 1023);
         Up   : constant Vector_Access := new Vector (0 .. 1023);
      begin
         for K in Gate'Range loop
            Gate (K) := Real (K - 512) / 4.0;
            Up (K) := 1.0;
         end loop;
         SwiGLU (Gate.all, Up.all);
         Put_Vector ("swiglu_grid", Gate.all);
      end;

      --  Grouped-query attention: two key/value heads shared by all query
      --  heads (columns 0 .. 2 * HS - 1 of the caches above).
      if C.N_Heads mod 2 = 0 then
         declare
            Keys2   : constant Matrix_Access :=
              new Matrix (0 .. Seq - 1, 0 .. 2 * HS - 1);
            Values2 : constant Matrix_Access :=
              new Matrix (0 .. Seq - 1, 0 .. 2 * HS - 1);
         begin
            for T in 0 .. Seq - 1 loop
               for K in 0 .. 2 * HS - 1 loop
                  Keys2 (T, K) := Keys (T, K);
                  Values2 (T, K) := Values (T, K);
               end loop;
            end loop;
            for K in X'Range loop
               Q (K) := X (K) * 16.0;
            end loop;
            Attention
              (Xb.all, Att.all, Q.all, Keys2.all, Values2.all, 7, HS);
            Put_Vector ("attn_gqa_out.p7", Xb.all);
            for H in 0 .. C.N_Heads - 1 loop
               Put_Vector
                 ("attn_gqa_w.p7.h" & Img (H), Att (H * Seq .. H * Seq + 7));
            end loop;
         end;
      end if;

      --  Attention at position 7 with every array away from index 0: Q
      --  and Xb as slices, Att inside a larger buffer, and caches whose
      --  rows and columns start at 2 and 3.  Must equal attn_out.p7 and
      --  attn_w.p7.h* for the last token.
      declare
         KV       : constant Positive := KV_Dim (C);
         Keys3    : constant Matrix_Access :=
           new Matrix (2 .. Seq + 1, 3 .. KV + 2);
         Values3  : constant Matrix_Access :=
           new Matrix (2 .. Seq + 1, 3 .. KV + 2);
         Big_Att  : constant Vector_Access :=
           new Vector (0 .. C.N_Heads * Seq + 3);
         Att_Span : constant Natural := C.N_Heads * Seq;
      begin
         for T in 0 .. Seq - 1 loop
            for K in 0 .. KV - 1 loop
               Keys3 (2 + T, 3 + K) := Keys (T, K);
               Values3 (2 + T, 3 + K) := Values (T, K);
            end loop;
         end loop;
         for K in X'Range loop
            Big_X (5 + K) := X (K) * 16.0;
         end loop;
         Attention
           (Big_Out (7 .. 6 + D), Big_Att (2 .. 1 + Att_Span),
            Big_X (5 .. 4 + D), Keys3.all, Values3.all, 7, HS);
         Put_Vector ("slice_attn_out.p7", Big_Out (7 .. 6 + D));
         for H in 0 .. C.N_Heads - 1 loop
            Put_Vector
              ("slice_attn_w.p7.h" & Img (H),
               Big_Att (2 + H * Seq .. 2 + H * Seq + 7));
         end loop;
      end;

      --  The typed kernels: for this checkpoint's shape, and RoPE and
      --  attention for a grouped-query shape (two key/value heads).
      Typed_Kernels (CP, C, "typed_", X.all, Keys.all, Values.all, True);
      if C.N_Heads mod 2 = 0 then
         declare
            Two_KV : Config := C;
         begin
            Two_KV.N_KV_Heads := 2;
            Typed_Kernels
              (CP, Two_KV, "typed_gqa_", X.all, Keys.all, Values.all, False);
         end;
      end if;
   end Dump_Kernels;

   procedure Dump_GPU (CP : Llamada.Model.Checkpoint) is
      C  : Config renames CP.Cfg;
      W  : Weights renames CP.W;
      D  : constant Positive := C.Dim;
      LW : Layer_Weights renames
        W.Layers (if C.N_Layers > 1 then 1 else 0);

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
      One     : constant Vector_Access := new Vector (0 .. 0);
      --  "fused": w1 x1 = 1 + 2**-11 + 2**-24 rounds (a tie, to even) to
      --  1 + 2**-11, which the running sum -(1 + 2**-11) cancels: 0, where
      --  an fma would give 2**-24.
      Fused_W : constant Matrix_Access := new Matrix (0 .. 0, 0 .. 1);
      Fused_X : constant Vector_Access := new Vector (0 .. 1);
      --  "subnormal": D products, each exact and below float's smallest
      --  normal, 2**-126; their sum crosses into the normal range.
      Sub_W   : constant Matrix_Access := new Matrix (0 .. 0, 0 .. D - 1);
      Sub_X   : constant Vector_Access := new Vector (0 .. D - 1);

      --  Every case, its matmuls through Mat, named as ref_dump names
      --  them, after Prefix.
      generic
         with procedure Mat (Xout : out Vector; X : Vector; W : Matrix);
      procedure Cases (Prefix : String);

      procedure Cases (Prefix : String) is
      begin
         for Token of Natural_List'(1, C.Vocab_Size - 1) loop
            declare
               Tag : constant String := Prefix & "tok" & Img (Token) & ".";
            begin
               for K in X'Range loop
                  X (K) := W.Token_Embedding (Token, K);
               end loop;
               RMS_Norm (Xb.all, X.all, LW.RMS_Att.all);
               Mat (Q.all, X.all, LW.Wq.all);
               Put_Vector (Tag & "matmul_wq", Q.all);
               Mat (Kv.all, X.all, LW.Wk.all);
               Put_Vector (Tag & "matmul_wk", Kv.all);
               Mat (Hb.all, X.all, LW.W1.all);
               Put_Vector (Tag & "matmul_w1", Hb.all);
               Mat (Logits.all, X.all, W.Classifier.all);
               Put_Vector (Tag & "matmul_wcls", Logits.all);
               Mat (Q.all, Xb.all, LW.Wq.all);
               Put_Vector (Tag & "chain_wq", Q.all);
               Big_X (5 .. 4 + D) := X.all;
               Mat (Big_Out (7 .. 6 + D), Big_X (5 .. 4 + D), LW.Wq.all);
               Put_Vector (Tag & "slice_wq", Big_Out (7 .. 6 + D));
            end;
         end loop;
         --  W2 takes Hidden_Dim inputs: its own row 0.
         for K in Xh'Range loop
            Xh (K) := LW.W2 (0, K);
         end loop;
         Mat (Y.all, Xh.all, LW.W2.all);
         Put_Vector (Prefix & "matmul_w2", Y.all);
         Mat (One.all, Fused_X.all, Fused_W.all);
         Put_Vector (Prefix & "fused", One.all);
         Mat (One.all, Sub_X.all, Sub_W.all);
         Put_Vector (Prefix & "subnormal", One.all);
      end Cases;

      procedure GPU_Cases is new Cases (Llamada.GPU.Matmul);
      procedure CPU_Cases is new Cases (Matmul);
   begin
      Fused_W (0, 0) := -(1.0 + 2#1.0#E-11);
      Fused_W (0, 1) := 1.0 + 2#1.0#E-12;
      Fused_X (0) := 1.0;
      Fused_X (1) := 1.0 + 2#1.0#E-12;
      for J in 0 .. D - 1 loop
         Sub_W (0, J) := (1.0 + Real (J mod 7) * 0.125) * 2#1.0#E-67;
         Sub_X (J) := (1.0 + Real (J mod 5) * 0.25) * 2#1.0#E-67;
      end loop;

      Llamada.GPU.Open;
      GPU_Cases ("");
      CPU_Cases ("cpu.");
   end Dump_GPU;

   --  The x87 control word of the calling task: MinGW's expf computes on
   --  the x87, so its precision control (64 bits in 16#037F#) decides
   --  what expf gives.
   function Control_Word return Unsigned_16 is
      W : Unsigned_16 := 0;
   begin
      System.Machine_Code.Asm
        ("fnstcw %0",
         Outputs  => Unsigned_16'Asm_Output ("=m", W),
         Volatile => True);
      return W;
   end Control_Word;

   function Hex_16 (U : Unsigned_16) return String is
      Digits_16 : constant String := "0123456789ABCDEF";
      R         : String (1 .. 4);
      V         : Unsigned_16 := U;
   begin
      for I in reverse R'Range loop
         R (I) := Digits_16 (Natural (V mod 16) + 1);
         V := V / 16;
      end loop;
      return R;
   end Hex_16;

   procedure Dump_GPU_Exp is
      Chunk   : constant := 2 ** 24;    --  floats a launch
      Slices  : constant := 64;         --  a chunk's items, for the tasks
      Slice   : constant := Chunk / Slices;
      Workers : constant Positive :=
        Positive (System.Multiprocessors.Number_Of_CPUs);
      Shown   : constant := 20;         --  differences printed at most

      type Word_Array is array (Natural range <>) of Unsigned_32;
      type Word_Array_Ref is access Word_Array;
      On_GPU  : constant Word_Array_Ref := new Word_Array (0 .. Chunk - 1);

      --  Each slice's count and first differences, combined in order.
      type Difference is record
         Input, CPU, GPU : Unsigned_32 := 0;
      end record;
      type Difference_Array is array (1 .. 4) of Difference;
      type Slice_Result is record
         Compared, Differ : Natural := 0;
         First            : Difference_Array;
      end record;
      type Slice_Results is array (1 .. Slices) of Slice_Result;
      Results : Slice_Results;

      type Word_List is array (1 .. Workers) of Unsigned_16;
      Task_Words : Word_List := (others => 0);

      Base     : Unsigned_32 := 0;
      Space    : Llamada.GPU.Workspace;
      Compared : Long_Long_Integer := 0;
      Differ   : Long_Long_Integer := 0;
      Printed  : Natural := 0;
      Main     : constant Unsigned_16 := Control_Word;
      Opened   : Unsigned_16;

      procedure Work (Item : Positive; Worker : Positive) is
         R : Slice_Result renames Results (Item);
      begin
         Task_Words (Worker) := Control_Word;
         R := (others => <>);
         for K in (Item - 1) * Slice .. Item * Slice - 1 loop
            declare
               Input : constant Unsigned_32 := Base + Unsigned_32 (K);
               X     : constant Real := From_Bits (Input);
            begin
               if X = X then  --  not a NaN
                  R.Compared := R.Compared + 1;
                  declare
                     CPU : constant Unsigned_32 := Bits (Math.Exp (X));
                  begin
                     if CPU /= On_GPU (K) then
                        R.Differ := R.Differ + 1;
                        if R.Differ <= R.First'Last then
                           R.First (R.Differ) := (Input, CPU, On_GPU (K));
                        end if;
                     end if;
                  end;
               end if;
            end;
         end loop;
      end Work;

      procedure Compare_All is new Llamada.Parallel_For (Work);
   begin
      Llamada.GPU.Open;
      Opened := Control_Word;
      Llamada.GPU.Create (Space);
      for C in 0 .. 2 ** 32 / Chunk - 1 loop
         Base := Unsigned_32 (C) * Chunk;
         Llamada.GPU.Exp_All (On_GPU.all'Address, Base, Chunk, Space);
         Compare_All (Slices, Workers);
         for R of Results loop
            Compared := Compared + Long_Long_Integer (R.Compared);
            Differ := Differ + Long_Long_Integer (R.Differ);
            for K in 1 .. Natural'Min (R.Differ, R.First'Last) loop
               if Printed < Shown then
                  Printed := Printed + 1;
                  Put_Line
                    ("exp " & Hex (R.First (K).Input)
                     & " cpu " & Hex (R.First (K).CPU)
                     & " gpu " & Hex (R.First (K).GPU));
               end if;
            end loop;
         end loop;
      end loop;

      declare
         Agree : Boolean := Opened = Main;
      begin
         for W of Task_Words loop
            Agree := Agree and then (W = Main or else W = 0);
         end loop;
         Put_Line
           ("x87 control word " & Hex_16 (Main) & " in the main task, "
            & Hex_16 (Opened) & " after GPU.Open, "
            & (if Agree then "the same" else "OTHERS") & " in "
            & Img (Workers) & " worker tasks");
      end;
      Put_Line
        ("exp " & Img (Compared) & " floats compared, " & Img (Differ)
         & " differ");
   end Dump_GPU_Exp;

   procedure Dump_GPU_Step (CP : Llamada.Model.Checkpoint) is
      C     : Config renames CP.Cfg;
      W     : Weights renames CP.W;
      D     : constant Positive := C.Dim;
      V     : constant Positive := C.Vocab_Size;
      Space : Llamada.GPU.Workspace;

      type Word_Array is array (Natural range <>) of Unsigned_32;
      type Long_Array is array (Natural range <>) of Long_Float;

      function Token (T : Natural) return Natural is
        ((T * 7919 + 1) mod V);

      function Row (M : Matrix; T : Natural) return Vector_Access is
         R : constant Vector_Access := new Vector (M'Range (2));
      begin
         for J in M'Range (2) loop
            R (J) := M (T, J);
         end loop;
         return R;
      end Row;

      function On_Device (M : Matrix) return Llamada.GPU.Device_Matrix is
         R : Llamada.GPU.Device_Matrix;
      begin
         Llamada.GPU.Upload (R, M'Address, M'Length (1), M'Length (2));
         return R;
      end On_Device;

      --  The loss's kernels on Count rows of Logits, against Targets, the
      --  mean's N: each position's loss (ended on the host, as Training
      --  will), and the logits' gradient, a row a hash and its first eight.
      procedure Loss_Case
        (Label   : String;
         Logits  : Matrix;
         Targets : Word_Array;
         N       : Positive;
         On_GPU  : Boolean)
      is
         Count  : constant Positive := Logits'Length (1);
         DL     : constant Matrix_Access :=
           new Matrix (0 .. Count - 1, 0 .. V - 1);
         Losses : Vector (0 .. Count - 1);
      begin
         if On_GPU then
            declare
               Dev     : constant Llamada.GPU.Device_Matrix :=
                 On_Device (Logits);
               E       : Llamada.GPU.Device_Matrix;
               Sums    : Long_Array (0 .. Count - 1);
               Shifted : Vector (0 .. Count - 1);
            begin
               Llamada.GPU.Allocate_Zero (E, Count, V);
               Llamada.GPU.Upload_Targets (Targets'Address, Count, Space);
               Llamada.GPU.Cross_Entropy_Rows (E, Dev, Count, Space);
               Llamada.GPU.Loss_Values
                 (Sums'Address, Shifted'Address, Count, Space);
               for T in 0 .. Count - 1 loop
                  --  Cross_Entropy's last lines, on the GPU's sum.
                  Losses (T) :=
                    -(Shifted (T)
                      - Math.Log
                          (Real (Long_Float'Min
                                   (Sums (T), Long_Float (Real'Last)))));
               end loop;
               Llamada.GPU.Cross_Entropy_Backward_Rows (E, Count, N, Space);
               Llamada.GPU.Download (DL.all'Address, E, Space);
            end;
         else
            for T in 0 .. Count - 1 loop
               declare
                  L  : constant Vector_Access := Row (Logits, T);
                  DX : constant Vector_Access := new Vector (0 .. V - 1);
               begin
                  Losses (T) := Cross_Entropy (L.all, Natural (Targets (T)));
                  Cross_Entropy_Backward
                    (DX.all, L.all, Natural (Targets (T)), N);
                  for J in DX'Range loop
                     DL (T, J) := DX (J);
                  end loop;
               end;
            end loop;
         end if;
         Put_Vector (Label & ".loss", Losses);
         for T in 0 .. Count - 1 loop
            declare
               R : constant Vector_Access := Row (DL.all, T);
            begin
               Put_Line (Label & ".dlogits.t" & Img (T) & " fnv "
                         & Hex (Fnv (R.all)));
               Put_Vector (Label & ".dlogits.t" & Img (T),
                           R (0 .. Natural'Min (7, V - 1)));
            end;
         end loop;
      end Loss_Case;

      --  Logits from the weights: the classifier times embedding rows (37
      --  positions' tokens, as "forward" picks them); then built rows, for
      --  paths real logits never take: a largest value tied between +0
      --  and -0 (the first kept), a spread so wide that nearly every
      --  exponential underflows, the largest in the last column, and the
      --  target at the largest.
      Count  : constant := 37;
      Logits : constant Matrix_Access :=
        new Matrix (0 .. Count - 1, 0 .. V - 1);
      Built  : constant Matrix_Access := new Matrix (0 .. 3, 0 .. V - 1);
      One    : constant Matrix_Access := new Matrix (0 .. 0, 0 .. V - 1);
      Targets       : Word_Array (0 .. Count - 1);
      Built_Targets : constant Word_Array (0 .. 3) :=
        (0, 7, Unsigned_32 (V - 2), Unsigned_32 (V - 1));
      X      : constant Vector_Access := new Vector (0 .. D - 1);
      Y      : constant Vector_Access := new Vector (0 .. V - 1);

      --  The forward kernels.  Rows from the weights: embedding rows (of
      --  tokens as "forward" picks them) for Dim and, cut, for KV_Dim and
      --  the caches; W2's rows for Hidden_Dim.
      H_Dim     : constant Positive := C.Hidden_Dim;
      KV        : constant Positive := KV_Dim (C);
      Seq       : constant Positive := C.Seq_Len;
      Head_Size : constant Positive := D / C.N_Heads;
      N_Heads   : constant Positive := C.N_Heads;
      LW        : Layer_Weights renames
        W.Layers (if C.N_Layers > 1 then 1 else 0);

      --  N rows of Width, row t from token Token (t + Shift)'s embedding
      --  (cut to Width), or for Width = Hidden_Dim, W2's row t + Shift.
      function Weight_Rows (N, Width, Shift : Natural) return Matrix_Access
      is
         M : constant Matrix_Access :=
           new Matrix (0 .. N - 1, 0 .. Width - 1);
      begin
         for T in 0 .. N - 1 loop
            for J in 0 .. Width - 1 loop
               M (T, J) :=
                 (if Width = H_Dim and then Width /= D
                  then LW.W2 ((T + Shift) mod D, J)
                  else W.Token_Embedding (Token (T + Shift), J));
            end loop;
         end loop;
         return M;
      end Weight_Rows;

      --  Each row's hash, and the first rows in full.
      procedure Put_Rows (Label : String; M : Matrix; Full : Natural) is
      begin
         for T in M'Range (1) loop
            declare
               R : constant Vector_Access := Row (M, T);
            begin
               Put_Line (Label & ".t" & Img (T) & " fnv " & Hex (Fnv (R.all)));
               if T < Full then
                  Put_Vector (Label & ".t" & Img (T), R.all);
               end if;
            end;
         end loop;
      end Put_Rows;

      function Copy (M : Matrix) return Matrix_Access is
         R : constant Matrix_Access := new Matrix (M'Range (1), M'Range (2));
      begin
         R.all := M;
         return R;
      end Copy;

      procedure Get (M : in out Matrix; Dev : Llamada.GPU.Device_Matrix) is
      begin
         Llamada.GPU.Download (M'Address, Dev, Space);
      end Get;

      --  RoPE's cosines and sines, a row a position: what Rope takes.
      Table : constant Matrix_Access :=
        new Matrix (0 .. Seq - 1, 0 .. Head_Size - 1);

      procedure Embed_Case
        (Label : String; Tokens : Word_Array; On_GPU : Boolean)
      is
         N : constant Positive := Tokens'Length;
         X : constant Matrix_Access := new Matrix (0 .. N - 1, 0 .. D - 1);
      begin
         if On_GPU then
            declare
               Dev : Llamada.GPU.Device_Matrix;
            begin
               Llamada.GPU.Allocate_Zero (Dev, N, D);
               Llamada.GPU.Upload_Tokens (Tokens'Address, N, Space);
               Llamada.GPU.Embed_Rows
                 (Dev, On_Device (W.Token_Embedding.all), N, Space);
               Get (X.all, Dev);
            end;
         else
            for T in 0 .. N - 1 loop
               for J in 0 .. D - 1 loop
                  X (T, J) := W.Token_Embedding (Natural (Tokens (T)), J);
               end loop;
            end loop;
         end if;
         Put_Rows (Label, X.all, 0);
      end Embed_Case;

      procedure Norm_Case
        (Label : String; X : Matrix; Weight : Vector; On_GPU : Boolean)
      is
         N : constant Positive := X'Length (1);
         O : constant Matrix_Access := new Matrix (X'Range (1), X'Range (2));
      begin
         if On_GPU then
            declare
               Dev : Llamada.GPU.Device_Matrix;
               WM  : constant Matrix_Access :=
                 new Matrix (0 .. 0, 0 .. Weight'Length - 1);
            begin
               for J in Weight'Range loop
                  WM (0, J - Weight'First) := Weight (J);
               end loop;
               Llamada.GPU.Allocate_Zero (Dev, N, X'Length (2));
               Llamada.GPU.RMS_Norm_Rows
                 (Dev, On_Device (X), On_Device (WM.all), N, Space);
               Get (O.all, Dev);
            end;
         else
            for T in 0 .. N - 1 loop
               declare
                  R : constant Vector_Access := new Vector (X'Range (2));
               begin
                  RMS_Norm (R.all, Row (X, T).all, Weight);
                  for J in R'Range loop
                     O (T, J) := R (J);
                  end loop;
               end;
            end loop;
         end if;
         Put_Rows (Label, O.all, 2);
      end Norm_Case;

      procedure Rope_Case
        (Label    : String;
         Q, K     : Matrix;
         Backward : Boolean;
         On_GPU   : Boolean)
      is
         N  : constant Positive := Q'Length (1);
         QO : constant Matrix_Access := Copy (Q);
         KO : constant Matrix_Access := Copy (K);
      begin
         if On_GPU then
            declare
               DQ : constant Llamada.GPU.Device_Matrix := On_Device (Q);
               DK : constant Llamada.GPU.Device_Matrix := On_Device (K);
            begin
               Llamada.GPU.Rope_Rows
                 (DQ, DK, On_Device (Table.all), Head_Size, N, Backward,
                  Space);
               Get (QO.all, DQ);
               Get (KO.all, DK);
            end;
         else
            for T in 0 .. N - 1 loop
               declare
                  QR : constant Vector_Access := Row (Q, T);
                  KR : constant Vector_Access := Row (K, T);
               begin
                  if Backward then
                     Rope_Backward (QR.all, KR.all, T, Head_Size);
                  else
                     Rope (QR.all, KR.all, T, Head_Size);
                  end if;
                  for J in QR'Range loop
                     QO (T, J) := QR (J);
                  end loop;
                  for J in KR'Range loop
                     KO (T, J) := KR (J);
                  end loop;
               end;
            end loop;
         end if;
         Put_Rows (Label & ".q", QO.all, 1);
         Put_Rows (Label & ".k", KO.all, 1);
      end Rope_Case;

      procedure Attention_Case
        (Label        : String;
         Q            : Matrix;
         Keys, Values : Matrix;
         On_GPU       : Boolean)
      is
         N   : constant Positive := Q'Length (1);
         Xb  : constant Matrix_Access := new Matrix (0 .. N - 1, 0 .. D - 1);
         Att : constant Matrix_Access :=
           new Matrix (0 .. N - 1, 0 .. N_Heads * Seq - 1);
      begin
         for V of Att.all loop
            V := 0.0;
         end loop;
         if On_GPU then
            declare
               DXb  : Llamada.GPU.Device_Matrix;
               DAtt : constant Llamada.GPU.Device_Matrix :=
                 On_Device (Att.all);
            begin
               Llamada.GPU.Allocate_Zero (DXb, N, D);
               Llamada.GPU.Attention_Rows
                 (DXb, DAtt, On_Device (Q), On_Device (Keys),
                  On_Device (Values), Head_Size, N, Space);
               Get (Xb.all, DXb);
               Get (Att.all, DAtt);
            end;
         else
            for T in 0 .. N - 1 loop
               declare
                  X : constant Vector_Access := new Vector (0 .. D - 1);
                  A : constant Vector_Access := Row (Att.all, T);
               begin
                  Attention (X.all, A.all, Row (Q, T).all, Keys, Values, T,
                             Head_Size);
                  for J in X'Range loop
                     Xb (T, J) := X (J);
                  end loop;
                  for J in A'Range loop
                     Att (T, J) := A (J);
                  end loop;
               end;
            end loop;
         end if;
         Put_Rows (Label & ".xb", Xb.all, 1);
         Put_Rows (Label & ".att", Att.all, 0);
      end Attention_Case;

      --  The kernels as Device_Engine runs them, a later position on its
      --  own.  Attention for positions First .. First + N - 1 alone (Q's
      --  rows), over every head.
      procedure Attention_From_Case
        (Label        : String;
         Q            : Matrix;
         Keys, Values : Matrix;
         First        : Natural;
         On_GPU       : Boolean)
      is
         N   : constant Positive := Q'Length (1);
         Xb  : constant Matrix_Access := new Matrix (0 .. N - 1, 0 .. D - 1);
         Att : constant Matrix_Access :=
           new Matrix (0 .. N - 1, 0 .. N_Heads * Seq - 1);
      begin
         for V of Att.all loop
            V := 0.0;
         end loop;
         if On_GPU then
            declare
               DXb  : Llamada.GPU.Device_Matrix;
               DAtt : constant Llamada.GPU.Device_Matrix :=
                 On_Device (Att.all);
            begin
               Llamada.GPU.Allocate_Zero (DXb, N, D);
               Llamada.GPU.Attention_Rows
                 (DXb, DAtt, On_Device (Q), On_Device (Keys),
                  On_Device (Values), Head_Size, N, Space, First => First);
               Get (Xb.all, DXb);
               Get (Att.all, DAtt);
            end;
         else
            for T in 0 .. N - 1 loop
               declare
                  X : constant Vector_Access := new Vector (0 .. D - 1);
                  A : constant Vector_Access := Row (Att.all, T);
               begin
                  Attention (X.all, A.all, Row (Q, T).all, Keys, Values,
                             First + T, Head_Size);
                  for J in X'Range loop
                     Xb (T, J) := X (J);
                  end loop;
                  for J in A'Range loop
                     Att (T, J) := A (J);
                  end loop;
               end;
            end loop;
         end if;
         Put_Rows (Label & ".xb", Xb.all, 1);
         Put_Rows (Label & ".att", Att.all, 0);
      end Attention_From_Case;

      --  RoPE of Q's one row at position Pos, the key a cache row seen
      --  through Rows_Of and the cosines and sines RoPE's table's row Pos
      --  the same way; every row of the cache shown, so that a write into
      --  another row shows too.
      procedure Rope_Row_Case
        (Label  : String;
         Q      : Matrix;
         Cache  : Matrix;
         Pos    : Natural;
         On_GPU : Boolean)
      is
         QO : constant Matrix_Access := Copy (Q);
         CO : constant Matrix_Access := Copy (Cache);
      begin
         if On_GPU then
            declare
               DQ : constant Llamada.GPU.Device_Matrix := On_Device (Q);
               DC : constant Llamada.GPU.Device_Matrix := On_Device (Cache);
            begin
               Llamada.GPU.Rope_Rows
                 (DQ, Llamada.GPU.Rows_Of (DC, Pos, 1),
                  Llamada.GPU.Rows_Of (On_Device (Table.all), Pos, 1),
                  Head_Size, 1, False, Space);
               Get (QO.all, DQ);
               Get (CO.all, DC);
            end;
         else
            declare
               QR : constant Vector_Access := Row (Q, 0);
               KR : constant Vector_Access := Row (Cache, Pos);
            begin
               Rope (QR.all, KR.all, Pos, Head_Size);
               for J in QR'Range loop
                  QO (0, J) := QR (J);
               end loop;
               for J in KR'Range loop
                  CO (Pos, J) := KR (J);
               end loop;
            end;
         end if;
         Put_Rows (Label & ".q", QO.all, 1);
         Put_Rows (Label & ".cache", CO.all, 0);
      end Rope_Row_Case;

      --  X's one row times WM, straight into the cache's row Pos through
      --  Rows_Of, as Device_Engine computes a position's key and value;
      --  every row of the cache shown.
      procedure Matmul_Row_Case
        (Label  : String;
         X      : Matrix;
         WM     : Matrix;
         Cache  : Matrix;
         Pos    : Natural;
         On_GPU : Boolean)
      is
         CO : constant Matrix_Access := Copy (Cache);
      begin
         if On_GPU then
            declare
               DC : constant Llamada.GPU.Device_Matrix := On_Device (Cache);
            begin
               Llamada.GPU.Matmul_Rows
                 (Llamada.GPU.Rows_Of (DC, Pos, 1), On_Device (X),
                  On_Device (WM), 1, Space);
               Get (CO.all, DC);
            end;
         else
            declare
               R : constant Vector_Access :=
                 new Vector (0 .. WM'Length (1) - 1);
            begin
               Matmul (R.all, Row (X, 0).all, WM);
               for J in R'Range loop
                  CO (Pos, J) := R (J);
               end loop;
            end;
         end if;
         Put_Rows (Label, CO.all, 0);
      end Matmul_Row_Case;

      procedure Add_Case (Label : String; A, B : Matrix; On_GPU : Boolean) is
         N : constant Positive := A'Length (1);
         O : constant Matrix_Access := new Matrix (A'Range (1), A'Range (2));
      begin
         if On_GPU then
            declare
               Dev : constant Llamada.GPU.Device_Matrix := On_Device (A);
            begin
               Llamada.GPU.Add_Rows (Dev, Dev, On_Device (B), N, Space);
               Get (O.all, Dev);
            end;
         else
            for T in A'Range (1) loop
               for J in A'Range (2) loop
                  O (T, J) := A (T, J) + B (T, J);
               end loop;
            end loop;
         end if;
         Put_Rows (Label, O.all, 0);
      end Add_Case;

      procedure SwiGLU_Case
        (Label : String; Hb, Hb2 : Matrix; On_GPU : Boolean)
      is
         N : constant Positive := Hb'Length (1);
         O : constant Matrix_Access :=
           new Matrix (Hb'Range (1), Hb'Range (2));
      begin
         if On_GPU then
            declare
               Dev : Llamada.GPU.Device_Matrix;
            begin
               Llamada.GPU.Allocate_Zero (Dev, N, Hb'Length (2));
               Llamada.GPU.SwiGLU_Rows
                 (Dev, On_Device (Hb), On_Device (Hb2), N, Space);
               Get (O.all, Dev);
            end;
         else
            for T in 0 .. N - 1 loop
               declare
                  R : constant Vector_Access := Row (Hb, T);
               begin
                  SwiGLU (R.all, Row (Hb2, T).all);
                  for J in R'Range loop
                     O (T, J) := R (J);
                  end loop;
               end;
            end loop;
         end if;
         Put_Rows (Label, O.all, 1);
      end SwiGLU_Case;

      Dims      : constant Matrix_Access := Weight_Rows (Count, D, 0);
      Dims2     : constant Matrix_Access := Weight_Rows (Count, D, 50);
      KVs       : constant Matrix_Access := Weight_Rows (Count, KV, 100);
      All_Q     : constant Matrix_Access := Weight_Rows (Seq, D, 0);
      All_K     : constant Matrix_Access := Weight_Rows (Seq, KV, 100);
      Keys      : constant Matrix_Access := Weight_Rows (Seq, KV, 200);
      Values    : constant Matrix_Access := Weight_Rows (Seq, KV, 300);
      Half      : constant Positive := Positive'Max (Head_Size, KV / 2);
      Keys_GQA  : constant Matrix_Access := Weight_Rows (Seq, Half, 200);
      Vals_GQA  : constant Matrix_Access := Weight_Rows (Seq, Half, 300);
      Hiddens   : constant Matrix_Access := Weight_Rows (Count, H_Dim, 0);
      Hiddens2  : constant Matrix_Access := Weight_Rows (Count, H_Dim, 7);
      One_Q     : constant Matrix_Access := Weight_Rows (1, D, 400);
      Three_Q   : constant Matrix_Access := Weight_Rows (3, D, 500);
      Wide      : constant Matrix_Access :=
        new Matrix (0 .. 0, 0 .. H_Dim - 1);
      Tokens    : Word_Array (0 .. Count - 1);

      procedure Forward_Cases (Prefix : String; On_GPU : Boolean) is
      begin
         Embed_Case (Prefix & "embed", Tokens, On_GPU);
         Norm_Case (Prefix & "rmsnorm", Dims.all, LW.RMS_Att.all, On_GPU);
         Rope_Case (Prefix & "rope", Dims.all, KVs.all, False, On_GPU);
         Rope_Case (Prefix & "rope_all", All_Q.all, All_K.all, False,
                    On_GPU);
         Rope_Case (Prefix & "rope_backward", Dims.all, KVs.all, True,
                    On_GPU);
         Attention_Case (Prefix & "attention", Dims.all, Keys.all,
                         Values.all, On_GPU);
         Attention_Case (Prefix & "attention_all", All_Q.all, Keys.all,
                         Values.all, On_GPU);
         if (D / Head_Size) mod (Half / Head_Size) = 0 then
            Attention_Case (Prefix & "attention_shared", Dims.all,
                            Keys_GQA.all, Vals_GQA.all, On_GPU);
         end if;
         Add_Case (Prefix & "add", Dims.all, Dims2.all, On_GPU);
         SwiGLU_Case (Prefix & "swiglu", Hiddens.all, Hiddens2.all, On_GPU);
         SwiGLU_Case (Prefix & "swiglu_built", Wide.all, Wide.all, On_GPU);
         --  One position on its own, as Device_Engine runs it: the last
         --  position, and a few from the middle (position 0 would hide a
         --  first position or a table row left out).
         Attention_From_Case (Prefix & "attention_last", One_Q.all,
                              Keys.all, Values.all, Seq - 1, On_GPU);
         Attention_From_Case (Prefix & "attention_from", Three_Q.all,
                              Keys.all, Values.all, Seq / 2, On_GPU);
         if (D / Head_Size) mod (Half / Head_Size) = 0 then
            Attention_From_Case (Prefix & "attention_shared_last",
                                 One_Q.all, Keys_GQA.all, Vals_GQA.all,
                                 Seq - 1, On_GPU);
         end if;
         Rope_Row_Case (Prefix & "rope_row_last", One_Q.all, Keys.all,
                        Seq - 1, On_GPU);
         Rope_Row_Case (Prefix & "rope_row", One_Q.all, Keys.all, 1, On_GPU);
         Matmul_Row_Case (Prefix & "matmul_row_last", One_Q.all,
                          LW.Wk.all, Values.all, Seq - 1, On_GPU);
         Matmul_Row_Case (Prefix & "matmul_row", One_Q.all, LW.Wv.all,
                          Values.all, Seq / 2, On_GPU);
      end Forward_Cases;

      --  The backward kernels.  RMS norm's and SwiGLU's from rows of the
      --  weights; attention's with the weights the CPU's Attention gives
      --  for those rows (a softmax over positions 0 .. t), the caches'
      --  gradients added into copies of the caches, so that a start other
      --  than 0 shows.

      procedure Norm_Back_Case
        (Label     : String;
         DOut, X   : Matrix;
         Weight    : Vector;
         Start     : Vector;
         On_GPU    : Boolean)
      is
         N  : constant Positive := X'Length (1);
         DX : constant Matrix_Access :=
           new Matrix (X'Range (1), X'Range (2));
         DW : constant Matrix_Access := new Matrix (0 .. 0, X'Range (2));
         WM : constant Matrix_Access := new Matrix (0 .. 0, X'Range (2));
      begin
         for J in X'Range (2) loop
            DW (0, J) := Start (Start'First + J);
            WM (0, J) := Weight (Weight'First + J);
         end loop;
         if On_GPU then
            declare
               DDX : Llamada.GPU.Device_Matrix;
               DDW : constant Llamada.GPU.Device_Matrix := On_Device (DW.all);
            begin
               Llamada.GPU.Allocate_Zero (DDX, N, X'Length (2));
               Llamada.GPU.RMS_Norm_Backward_Rows
                 (DDX, DDW, On_Device (DOut), On_Device (X),
                  On_Device (WM.all), N, Space);
               Get (DX.all, DDX);
               Get (DW.all, DDW);
            end;
         else
            declare
               G : constant Vector_Access := Row (DW.all, 0);
            begin
               for T in 0 .. N - 1 loop
                  declare
                     R : constant Vector_Access := new Vector (X'Range (2));
                  begin
                     RMS_Norm_Backward
                       (R.all, G.all, Row (DOut, T).all, Row (X, T).all,
                        Weight);
                     for J in R'Range loop
                        DX (T, J) := R (J);
                     end loop;
                  end;
               end loop;
               for J in G'Range loop
                  DW (0, J) := G (J);
               end loop;
            end;
         end if;
         Put_Rows (Label & ".dx", DX.all, 1);
         Put_Rows (Label & ".dweight", DW.all, 1);
      end Norm_Back_Case;

      procedure SwiGLU_Back_Case
        (Label       : String;
         DH, Hb, Hb2 : Matrix;
         On_GPU      : Boolean)
      is
         N    : constant Positive := Hb'Length (1);
         DHb  : constant Matrix_Access :=
           new Matrix (Hb'Range (1), Hb'Range (2));
         DHb2 : constant Matrix_Access :=
           new Matrix (Hb'Range (1), Hb'Range (2));
      begin
         if On_GPU then
            declare
               D1, D2 : Llamada.GPU.Device_Matrix;
            begin
               Llamada.GPU.Allocate_Zero (D1, N, Hb'Length (2));
               Llamada.GPU.Allocate_Zero (D2, N, Hb'Length (2));
               Llamada.GPU.SwiGLU_Backward_Rows
                 (D1, D2, On_Device (DH), On_Device (Hb), On_Device (Hb2), N,
                  Space);
               Get (DHb.all, D1);
               Get (DHb2.all, D2);
            end;
         else
            for T in 0 .. N - 1 loop
               declare
                  R1 : constant Vector_Access := new Vector (Hb'Range (2));
                  R2 : constant Vector_Access := new Vector (Hb'Range (2));
               begin
                  SwiGLU_Backward
                    (R1.all, R2.all, Row (DH, T).all, Row (Hb, T).all,
                     Row (Hb2, T).all);
                  for J in R1'Range loop
                     DHb (T, J) := R1 (J);
                     DHb2 (T, J) := R2 (J);
                  end loop;
               end;
            end loop;
         end if;
         Put_Rows (Label & ".dhb", DHb.all, 1);
         Put_Rows (Label & ".dhb2", DHb2.all, 1);
      end SwiGLU_Back_Case;

      procedure Attention_Back_Case
        (Label        : String;
         Q, DXb       : Matrix;
         Keys, Values : Matrix;
         On_GPU       : Boolean)
      is
         N    : constant Positive := Q'Length (1);
         Att  : constant Matrix_Access :=
           new Matrix (0 .. N - 1, 0 .. N_Heads * Seq - 1);
         DS   : constant Matrix_Access :=
           new Matrix (0 .. N - 1, 0 .. N_Heads * Seq - 1);
         DQ   : constant Matrix_Access := new Matrix (0 .. N - 1, 0 .. D - 1);
         DK   : constant Matrix_Access := Copy (Keys);
         DV   : constant Matrix_Access := Copy (Values);
      begin
         --  The weights, from the CPU's Attention (on both sides).
         for V of Att.all loop
            V := 0.0;
         end loop;
         for V of DS.all loop
            V := 0.0;
         end loop;
         for T in 0 .. N - 1 loop
            declare
               X : constant Vector_Access := new Vector (0 .. D - 1);
               A : constant Vector_Access := Row (Att.all, T);
            begin
               Attention (X.all, A.all, Row (Q, T).all, Keys, Values, T,
                          Head_Size);
               for J in A'Range loop
                  Att (T, J) := A (J);
               end loop;
            end;
         end loop;
         if On_GPU then
            declare
               DDQ  : Llamada.GPU.Device_Matrix;
               DDK  : constant Llamada.GPU.Device_Matrix := On_Device (DK.all);
               DDV  : constant Llamada.GPU.Device_Matrix := On_Device (DV.all);
               DDS  : constant Llamada.GPU.Device_Matrix := On_Device (DS.all);
            begin
               Llamada.GPU.Allocate_Zero (DDQ, N, D);
               Llamada.GPU.Attention_Backward_Rows
                 (DDQ, DDK, DDV, DDS, On_Device (DXb), On_Device (Att.all),
                  On_Device (Q), On_Device (Keys), On_Device (Values),
                  Head_Size, N, Space);
               Get (DQ.all, DDQ);
               Get (DK.all, DDK);
               Get (DV.all, DDV);
               Get (DS.all, DDS);
            end;
         else
            for T in 0 .. N - 1 loop
               declare
                  R  : constant Vector_Access := new Vector (0 .. D - 1);
                  SC : constant Vector_Access := Row (DS.all, T);
               begin
                  Attention_Backward
                    (R.all, DK.all, DV.all, SC.all, Row (DXb, T).all,
                     Row (Att.all, T).all, Row (Q, T).all, Keys, Values, T,
                     Head_Size);
                  for J in R'Range loop
                     DQ (T, J) := R (J);
                  end loop;
                  --  The positions this one reads: 0 .. T of each head.
                  for H in 0 .. N_Heads - 1 loop
                     for S in 0 .. T loop
                        DS (T, H * Seq + S) := SC (H * Seq + S);
                     end loop;
                  end loop;
               end;
            end loop;
         end if;
         Put_Rows (Label & ".dq", DQ.all, 1);
         Put_Rows (Label & ".dkeys", DK.all, 1);
         Put_Rows (Label & ".dvalues", DV.all, 1);
         Put_Rows (Label & ".ds", DS.all, 0);
      end Attention_Back_Case;

      Hiddens3 : constant Matrix_Access := Weight_Rows (Count, H_Dim, 13);
      Grads    : constant Matrix_Access := Weight_Rows (Seq, D, 150);

      procedure Backward_Cases (Prefix : String; On_GPU : Boolean) is
      begin
         Norm_Back_Case (Prefix & "rmsnorm_back", Dims2.all, Dims.all,
                         LW.RMS_FFN.all, LW.RMS_Att.all, On_GPU);
         SwiGLU_Back_Case (Prefix & "swiglu_back", Hiddens3.all,
                           Hiddens.all, Hiddens2.all, On_GPU);
         SwiGLU_Back_Case (Prefix & "swiglu_back_built", Wide.all, Wide.all,
                           Wide.all, On_GPU);
         Attention_Back_Case (Prefix & "attention_back", Dims.all, Dims2.all,
                              Keys.all, Values.all, On_GPU);
         Attention_Back_Case (Prefix & "attention_back_all", All_Q.all,
                              Grads.all, Keys.all, Values.all, On_GPU);
         if (D / Head_Size) mod (Half / Head_Size) = 0 then
            Attention_Back_Case (Prefix & "attention_back_shared", Dims.all,
                                 Dims2.all, Keys_GQA.all, Vals_GQA.all,
                                 On_GPU);
         end if;
      end Backward_Cases;

      procedure Cases (Prefix : String; On_GPU : Boolean) is
      begin
         Forward_Cases (Prefix, On_GPU);
         Backward_Cases (Prefix, On_GPU);
         Loss_Case (Prefix & "loss_weights", Logits.all, Targets, 100,
                    On_GPU);
         Loss_Case (Prefix & "loss_one", One.all, (0 => 3), 1, On_GPU);
         Loss_Case (Prefix & "loss_built", Built.all, Built_Targets, 4,
                    On_GPU);
      end Cases;
   begin
      for T in 0 .. Count - 1 loop
         for J in X'Range loop
            X (J) := W.Token_Embedding (Token (T), J);
         end loop;
         Matmul (Y.all, X.all, W.Classifier.all);
         for J in Y'Range loop
            Logits (T, J) := Y (J);
         end loop;
         Targets (T) := Unsigned_32 (Token (T + 1));
      end loop;
      for J in 0 .. V - 1 loop
         One (0, J) := Logits (Count - 1, J);
         Built (0, J) := (if J mod 2 = 0 then -0.0 else 0.0);
         Built (1, J) := Real (J mod 7) * 40.0 - 120.0;
         Built (2, J) := Real (J mod 13) * 0.25;
         Built (3, J) := Real (J mod 5) - 2.0;
      end loop;
      Built (0, 5) := -1.0;
      Built (2, V - 1) := 9.5;
      Built (3, V - 1) := 4.0;
      for T in 0 .. Count - 1 loop
         Tokens (T) := Unsigned_32 (if T mod 4 = 1 then 5 else Token (T));
      end loop;
      Tokens (Count - 1) := Unsigned_32 (V - 1);
      for J in 0 .. H_Dim - 1 loop
         --  -0.3 H_Dim / 2 .. 0.3 H_Dim / 2: past +-89, where exp (-x)
         --  overflows and the sigmoid is 0 (or 1).
         Wide (0, J) := Real (J - H_Dim / 2) * 0.3;
      end loop;
      for T in 0 .. Seq - 1 loop
         for P in 0 .. Head_Size / 2 - 1 loop
            declare
               Val : constant Real := Math.Rope_Angle (T, 2 * P, Head_Size);
            begin
               Table (T, 2 * P) := Math.Cos (Val);
               Table (T, 2 * P + 1) := Math.Sin (Val);
            end;
         end loop;
      end loop;

      Llamada.GPU.Open;
      Llamada.GPU.Create (Space);
      Cases ("", On_GPU => True);
      Cases ("cpu.", On_GPU => False);

      --  The loss's kernels on a whole window, 256 positions (the 37
      --  rows over again), timed, on standard error only.
      declare
         use Ada.Real_Time;
         Window : constant := 256;
         Big    : constant Matrix_Access :=
           new Matrix (0 .. Window - 1, 0 .. V - 1);
         Tgt    : Word_Array (0 .. Window - 1);
         Dev, E : Llamada.GPU.Device_Matrix;
         Sums   : Long_Array (0 .. Window - 1);
         Sh     : Vector (0 .. Window - 1);
         Began  : Time;
      begin
         for T in 0 .. Window - 1 loop
            for J in 0 .. V - 1 loop
               Big (T, J) := Logits (T mod Count, J);
            end loop;
            Tgt (T) := Targets (T mod Count);
         end loop;
         Dev := On_Device (Big.all);
         Llamada.GPU.Allocate_Zero (E, Window, V);
         Llamada.GPU.Upload_Targets (Tgt'Address, Window, Space);
         for Round in 1 .. 3 loop
            declare
               Mid : Time;
            begin
               Began := Clock;
               Llamada.GPU.Cross_Entropy_Rows (E, Dev, Window, Space);
               Llamada.GPU.Loss_Values
                 (Sums'Address, Sh'Address, Window, Space);
               Mid := Clock;
               Llamada.GPU.Cross_Entropy_Backward_Rows
                 (E, Window, 512, Space);
               Llamada.GPU.Synchronize (Space);
               Put_Line
                 (Standard_Error,
                  "loss kernels, 256 positions, round" & Round'Image & ":"
                  & " forward"
                  & Duration'Image (To_Duration (Mid - Began) * 1000.0)
                  & " ms, backward"
                  & Duration'Image (To_Duration (Clock - Mid) * 1000.0)
                  & " ms");
            end;
         end loop;
      end;
   end Dump_GPU_Step;

   procedure Dump_GPU_Backward (CP : Llamada.Model.Checkpoint) is
      C  : Config renames CP.Cfg;
      W  : Weights renames CP.W;
      D  : constant Positive := C.Dim;
      H  : constant Positive := C.Hidden_Dim;
      KV : constant Positive := KV_Dim (C);
      V  : constant Positive := C.Vocab_Size;
      LW : Layer_Weights renames
        W.Layers (if C.N_Layers > 1 then 1 else 0);
      Count : constant Positive := 37;  --  positions, as in "sequence"
      Space : Llamada.GPU.Workspace;

      --  Rows from the weights, of each length a kernel takes: embedding
      --  rows (of a token as "forward" picks them) for Dim, their first
      --  KV_Dim elements for KV_Dim, W2's rows for Hidden_Dim, embedding
      --  columns for Vocab_Size.
      type Kind is (Of_Dim, Of_KV, Of_Hidden, Of_Vocab);

      function Length (K : Kind) return Positive is
        (case K is
            when Of_Dim => D, when Of_KV => KV, when Of_Hidden => H,
            when Of_Vocab => V);

      function Token (T : Natural) return Natural is
        ((T * 7919 + 1) mod V);

      function Rows (K : Kind; N : Positive) return Matrix_Access is
         M : constant Matrix_Access :=
           new Matrix (0 .. N - 1, 0 .. Length (K) - 1);
      begin
         for T in M'Range (1) loop
            for J in M'Range (2) loop
               M (T, J) :=
                 (case K is
                     when Of_Dim | Of_KV => W.Token_Embedding (Token (T), J),
                     when Of_Hidden      => LW.W2 (T mod D, J),
                     when Of_Vocab       => W.Token_Embedding (J, T mod D));
            end loop;
         end loop;
         return M;
      end Rows;

      function Row (M : Matrix; T : Natural) return Vector_Access is
         R : constant Vector_Access := new Vector (M'Range (2));
      begin
         for J in M'Range (2) loop
            R (J) := M (T, J);
         end loop;
         return R;
      end Row;

      --  A hash line for every 64 rows of M, in order.
      procedure Put_Hashes (Label : String; M : Matrix) is
         First : Natural := M'First (1);
      begin
         while First <= M'Last (1) loop
            declare
               Last : constant Natural :=
                 Natural'Min (First + 63, M'Last (1));
               Hash : Unsigned_64 := Fnv_Basis;
            begin
               for I in First .. Last loop
                  for J in M'Range (2) loop
                     Hash := (Hash xor Unsigned_64 (Bits (M (I, J))))
                       * 16#0000_0100_0000_01B3#;
                  end loop;
               end loop;
               Put_Line
                 (Label & ".rows" & Img (First) & " fnv " & Hex (Hash));
            end;
            First := First + 64;
         end loop;
      end Put_Hashes;

      function On_Device (M : Matrix) return Llamada.GPU.Device_Matrix is
         R : Llamada.GPU.Device_Matrix;
      begin
         Llamada.GPU.Upload (R, M'Address, M'Length (1), M'Length (2));
         return R;
      end On_Device;

      --  DX (t) := WM' DY (t) for N positions, DY's rows from the weights.
      procedure Input_Case
        (Label : String; WM : Matrix; DY : Matrix; On_GPU : Boolean)
      is
         N  : constant Positive := DY'Length (1);
         DX : constant Matrix_Access :=
           new Matrix (0 .. N - 1, 0 .. WM'Length (2) - 1);
         X  : constant Vector_Access := new Vector (0 .. WM'Length (2) - 1);
      begin
         if On_GPU then
            declare
               Dev : Llamada.GPU.Device_Matrix;
            begin
               Llamada.GPU.Allocate_Zero (Dev, N, WM'Length (2));
               Llamada.GPU.Matmul_Backward_Input_Rows
                 (Dev, On_Device (DY), On_Device (WM), N, Space);
               Llamada.GPU.Download (DX.all'Address, Dev, Space);
            end;
         else
            for T in 0 .. N - 1 loop
               Matmul_Backward_Input
                 (X.all, Row (DY, DY'First (1) + T).all, WM);
               for J in X'Range loop
                  DX (T, J) := X (J);
               end loop;
            end loop;
         end if;
         for T in 0 .. N - 1 loop
            Put_Vector (Label & ".t" & Img (T), Row (DX.all, T).all);
         end loop;
      end Input_Case;

      --  DW starts as WM itself, then += DY (t) X (t)' for t in order.
      procedure Weights_Case
        (Label : String; WM : Matrix; DY, X : Matrix; On_GPU : Boolean)
      is
         DW : constant Matrix_Access :=
           new Matrix (WM'Range (1), WM'Range (2));
         N  : constant Positive := DY'Length (1);
      begin
         DW.all := WM;
         if On_GPU then
            declare
               Dev : constant Llamada.GPU.Device_Matrix := On_Device (DW.all);
            begin
               Llamada.GPU.Matmul_Backward_Weights_Rows
                 (Dev, On_Device (DY), On_Device (X), N, Space);
               Llamada.GPU.Download (DW.all'Address, Dev, Space);
            end;
         else
            for T in 0 .. N - 1 loop
               Matmul_Backward_Weights
                 (DW.all, Row (DY, DY'First (1) + T).all,
                  Row (X, X'First (1) + T).all);
            end loop;
         end if;
         Put_Hashes (Label, DW.all);
      end Weights_Case;

      --  The embedding's gradient, starting as the embedding itself: row
      --  Tokens (t) += DX (t) for t in order, as Training.Backward adds
      --  them on the CPU.
      procedure Embedding_Case
        (Label : String; Tokens : Natural_List; On_GPU : Boolean)
      is
         N   : constant Positive := Tokens'Length;
         DE  : constant Matrix_Access := new Matrix (0 .. V - 1, 0 .. D - 1);
         DX  : constant Matrix_Access := new Matrix (0 .. N - 1, 0 .. D - 1);
         Ids : array (0 .. N - 1) of Unsigned_32;
         Seen : array (0 .. V - 1) of Boolean := (others => False);
      begin
         DE.all := W.Token_Embedding.all;
         for T in 0 .. N - 1 loop
            Ids (T) := Unsigned_32 (Tokens (Tokens'First + T));
            for J in 0 .. D - 1 loop
               DX (T, J) := LW.Wq (T mod D, J);
            end loop;
         end loop;
         if On_GPU then
            declare
               Dev : constant Llamada.GPU.Device_Matrix := On_Device (DE.all);
            begin
               Llamada.GPU.Upload_Tokens (Ids'Address, N, Space);
               Llamada.GPU.Embedding_Backward
                 (Dev, On_Device (DX.all), N, Space);
               Llamada.GPU.Download (DE.all'Address, Dev, Space);
            end;
         else
            for T in 0 .. N - 1 loop
               for J in 0 .. D - 1 loop
                  DE (Natural (Ids (T)), J) :=
                    DE (Natural (Ids (T)), J) + DX (T, J);
               end loop;
            end loop;
         end if;
         for T of Tokens loop
            if not Seen (T) then
               Seen (T) := True;
               Put_Vector (Label & ".token" & Img (T), Row (DE.all, T).all);
            end if;
         end loop;
         Put_Hashes (Label, DE.all);
      end Embedding_Case;

      --  Into := Into + From, element by element, as Add_Gradients adds.
      procedure Add_Case
        (Label : String; Into, From : Matrix; On_GPU : Boolean)
      is
         Sum : constant Matrix_Access :=
           new Matrix (Into'Range (1), Into'Range (2));
      begin
         Sum.all := Into;
         if On_GPU then
            declare
               Dev : constant Llamada.GPU.Device_Matrix := On_Device (Sum.all);
            begin
               Llamada.GPU.Add (Dev, On_Device (From), Space);
               Llamada.GPU.Download (Sum.all'Address, Dev, Space);
            end;
         else
            for I in Sum'Range (1) loop
               for J in Sum'Range (2) loop
                  Sum (I, J) := Sum (I, J) + From (I, J);
               end loop;
            end loop;
         end if;
         Put_Hashes (Label, Sum.all);
      end Add_Case;

      --  "saturate": sums past float's largest, which the input gradient
      --  kernel takes in double, then to the largest float with the sign
      --  (Math.To_Real): column 0 sums 2**101 at t = 0 and 2**201 at t = 1,
      --  column 1 the same negated, column 2 cancels exactly; column 3 is
      --  Real'Last + 2**103, halfway to 2**128, which rounds to even:
      --  infinity, so the largest float; column 4 is Real'Last + 2**102,
      --  which rounds down to it; column 5 is column 3 negated.
      Sat_W  : constant Matrix_Access := new Matrix (0 .. 1, 0 .. 5);
      Sat_DY : constant Matrix_Access := new Matrix (0 .. 1, 0 .. 1);

      procedure Cases (Prefix : String; On_GPU : Boolean) is
         Dim_Rows    : constant Matrix_Access := Rows (Of_Dim, Count);
         KV_Rows     : constant Matrix_Access := Rows (Of_KV, Count);
         Hidden_Rows : constant Matrix_Access := Rows (Of_Hidden, Count);
         Vocab_Rows  : constant Matrix_Access := Rows (Of_Vocab, Count);
         First_Row   : constant Matrix_Access := Rows (Of_Dim, 1);
         Repeated    : Natural_List (1 .. Count);
      begin
         --  Every weight shape; Wq also for one position.
         Input_Case (Prefix & "mbi_wq", LW.Wq.all, Dim_Rows.all, On_GPU);
         Input_Case (Prefix & "mbi_wq_one", LW.Wq.all, First_Row.all,
                     On_GPU);
         Input_Case (Prefix & "mbi_wk", LW.Wk.all, KV_Rows.all, On_GPU);
         Input_Case (Prefix & "mbi_w1", LW.W1.all, Hidden_Rows.all, On_GPU);
         Input_Case (Prefix & "mbi_w2", LW.W2.all, Dim_Rows.all, On_GPU);
         Input_Case (Prefix & "mbi_wcls", W.Classifier.all, Vocab_Rows.all,
                     On_GPU);
         Input_Case (Prefix & "saturate", Sat_W.all, Sat_DY.all, On_GPU);

         Weights_Case (Prefix & "mbw_wq", LW.Wq.all, Dim_Rows.all,
                       Dim_Rows.all, On_GPU);
         Weights_Case (Prefix & "mbw_wq_one", LW.Wq.all, First_Row.all,
                       First_Row.all, On_GPU);
         Weights_Case (Prefix & "mbw_wk", LW.Wk.all, KV_Rows.all,
                       Dim_Rows.all, On_GPU);
         Weights_Case (Prefix & "mbw_w1", LW.W1.all, Hidden_Rows.all,
                       Dim_Rows.all, On_GPU);
         Weights_Case (Prefix & "mbw_w2", LW.W2.all, Dim_Rows.all,
                       Hidden_Rows.all, On_GPU);
         Weights_Case (Prefix & "mbw_wcls", W.Classifier.all, Vocab_Rows.all,
                       Dim_Rows.all, On_GPU);

         --  Token 5 every third position, the last token last: rows added
         --  to more than once, in position order.
         for T in Repeated'Range loop
            Repeated (T) := (if T mod 3 = 1 then 5 else Token (T));
         end loop;
         Repeated (Repeated'Last) := V - 1;
         Embedding_Case (Prefix & "embedding", Repeated, On_GPU);
         Embedding_Case (Prefix & "embedding_one", (1 => V - 1), On_GPU);

         Add_Case (Prefix & "add_wq", LW.Wq.all, LW.Wo.all, On_GPU);
         Add_Case (Prefix & "add_wcls", W.Classifier.all,
                   W.Token_Embedding.all, On_GPU);
      end Cases;

      Big : constant Real := 2#1.0#E100;
   begin
      for Sign in 0 .. 1 loop
         declare
            S : constant Real := (if Sign = 0 then 1.0 else -1.0);
         begin
            Sat_W (Sign, 0) := Big;
            Sat_W (Sign, 1) := -Big;
            Sat_W (Sign, 2) := S * Big;
            Sat_DY (0, Sign) := 1.0;
            Sat_DY (1, Sign) := Big;
         end;
      end loop;
      Sat_W (0, 3) := Real'Last;
      Sat_W (1, 3) := 2#1.0#E103;
      Sat_W (0, 4) := Real'Last;
      Sat_W (1, 4) := 2#1.0#E102;
      Sat_W (0, 5) := -Real'Last;
      Sat_W (1, 5) := -2#1.0#E103;

      Llamada.GPU.Open;
      Llamada.GPU.Create (Space);
      Cases ("", On_GPU => True);
      Cases ("cpu.", On_GPU => False);
   end Dump_GPU_Backward;

   procedure Dump_TF32 (CP : Llamada.Model.Checkpoint) is
      use Llamada.GPU;
      C  : Config renames CP.Cfg;
      W  : Weights renames CP.W;
      D  : constant Positive := C.Dim;
      V  : constant Positive := C.Vocab_Size;
      LW : Layer_Weights renames
        W.Layers (if C.N_Layers > 1 then 1 else 0);
      Space : Workspace;
      Cases : Natural := 0;

      type Operation is (Forward, Input, Of_Weights);

      --  |x|, but at least Floor: below it, rounding x to TF32 is
      --  bounded by 2^-11 of Floor, and its lo part by 2^-22.
      Floor : constant Real := 2.0 ** (-115);

      function Token (T : Natural) return Natural is ((T * 7919 + 1) mod V);

      --  N rows from the weights: embedding rows (Dim), W2's rows
      --  (Hidden_Dim), embedding columns (Vocab_Size), as gpu_backward.
      type Kind is (Of_Dim, Of_Hidden, Of_Vocab);

      function Rows (K : Kind; N : Positive) return Matrix_Access is
         Len : constant Positive :=
           (case K is when Of_Dim => D, when Of_Hidden => C.Hidden_Dim,
                      when Of_Vocab => V);
         M   : constant Matrix_Access := new Matrix (0 .. N - 1, 0 .. Len - 1);
      begin
         for T in M'Range (1) loop
            for J in M'Range (2) loop
               M (T, J) :=
                 (case K is
                     when Of_Dim    => W.Token_Embedding (Token (T), J),
                     when Of_Hidden => LW.W2 (T mod D, J),
                     when Of_Vocab  => W.Token_Embedding (J, T mod D));
            end loop;
         end loop;
         return M;
      end Rows;

      --  A Rows by Cols matrix of the embedding's floats, picked from
      --  Offset on, for shapes no layer has.
      function Built (Rows, Cols, Offset : Positive) return Matrix_Access is
         M : constant Matrix_Access :=
           new Matrix (0 .. Rows - 1, 0 .. Cols - 1);
      begin
         for I in M'Range (1) loop
            for J in M'Range (2) loop
               M (I, J) := W.Token_Embedding
                 ((I * 131 + J * 7 + Offset) mod V,
                  (I + 3 * J + Offset) mod D);
            end loop;
         end loop;
         return M;
      end Built;

      function Copy (M : Matrix) return Matrix_Access is
         R : constant Matrix_Access := new Matrix (M'Range (1), M'Range (2));
      begin
         R.all := M;
         return R;
      end Copy;

      --  max (|x|, Floor), or |x| without the floor.
      function Magnitudes (M : Matrix; Floored : Boolean := True)
        return Matrix_Access
      is
         R : constant Matrix_Access := new Matrix (M'Range (1), M'Range (2));
      begin
         for I in M'Range (1) loop
            for J in M'Range (2) loop
               R (I, J) :=
                 (if Floored then Real'Max (abs M (I, J), Floor)
                  else abs M (I, J));
            end loop;
         end loop;
         return R;
      end Magnitudes;

      function Row (M : Matrix; T : Natural) return Vector_Access is
         R : constant Vector_Access := new Vector (M'Range (2));
      begin
         for J in M'Range (2) loop
            R (J) := M (T, J);
         end loop;
         return R;
      end Row;

      function On_Device (M : Matrix) return Device_Matrix is
         R : Device_Matrix;
      begin
         Upload (R, M'Address, M'Length (1), M'Length (2));
         return R;
      end On_Device;

      --  Op on the GPU with How: Forward, Out (t) := WM X (t); Input,
      --  Out (t) := WM' X (t); Of_Weights, Out := C0 + the sum over t of
      --  X (t) Y (t)'.  Out's shape is Out_Rows by Out_Cols.
      function On_GPU
        (Op : Operation; How : Precision; WM, X, Y, C0 : Matrix;
         Out_Rows, Out_Cols : Positive) return Matrix_Access
      is
         R   : constant Matrix_Access :=
           new Matrix (0 .. Out_Rows - 1, 0 .. Out_Cols - 1);
         Dev : Device_Matrix;
      begin
         Set_Precision (Space, How);
         case Op is
            when Forward =>
               Allocate_Zero (Dev, Out_Rows, Out_Cols);
               Matmul_Rows
                 (Dev, On_Device (X), On_Device (WM), X'Length (1), Space);
            when Input =>
               Allocate_Zero (Dev, Out_Rows, Out_Cols);
               Matmul_Backward_Input_Rows
                 (Dev, On_Device (X), On_Device (WM), X'Length (1), Space);
            when Of_Weights =>
               Dev := On_Device (C0);
               Matmul_Backward_Weights_Rows
                 (Dev, On_Device (X), On_Device (Y), X'Length (1), Space);
         end case;
         Download (R.all'Address, Dev, Space);
         return R;
      end On_GPU;

      --  The same on the CPU, with Llamada.Kernels.
      function On_CPU
        (Op : Operation; WM, X, Y, C0 : Matrix;
         Out_Rows, Out_Cols : Positive) return Matrix_Access
      is
         R   : constant Matrix_Access :=
           new Matrix (0 .. Out_Rows - 1, 0 .. Out_Cols - 1);
         Res : constant Vector_Access := new Vector (0 .. Out_Cols - 1);
      begin
         if Op = Of_Weights then
            R.all := C0;
            for T in X'Range (1) loop
               Matmul_Backward_Weights
                 (R.all, Row (X, T).all, Row (Y, T).all);
            end loop;
            return R;
         end if;
         for T in X'Range (1) loop
            if Op = Forward then
               Llamada.Kernels.Matmul (Res.all, Row (X, T).all, WM);
            else
               Matmul_Backward_Input (Res.all, Row (X, T).all, WM);
            end if;
            for J in Res'Range loop
               R (T, J) := Res (J);
            end loop;
         end loop;
         return R;
      end On_CPU;

      --  The bound on |GPU - CPU| for one element: Terms products summed
      --  (in chunks of Split_Terms past that), Sum an upper bound on
      --  |C0| + the sum of max (|a|, Floor) * max (|b|, Floor) over the
      --  terms.
      --    Splitting: lo is within 2^-11 of x - hi, itself within 2^-11 of
      --  x (cvt.rna), so hi * lo + lo * hi + hi * hi loses at most
      --  3 * 2^-22 + 2^-31 of a product.
      --    Each 8 terms: three mmas from zero.  Within one, the terms are
      --  aligned to the largest and cut below 2^-24 of it, then the sum is
      --  cut to float (a probe on this GPU found both, toward zero; NVIDIA
      --  doesn't document it): at most 11 * 2^-24 of the mma's terms' and
      --  C's sizes, 14 * 2^-24 done as two passes of 4 terms.  Taken as
      --  2^-20 an mma, C never bigger than the 8 terms: at most 4 * 2^-20
      --  of the 8 terms' sizes.
      --    The running sum: C0, then each 8 added in float to nearest,
      --  gamma (blocks + 1) of float of the sizes (2^-8 more for products
      --  rounded up); a split sum's chunks are added in double and rounded
      --  once, 2^-23 more.
      --    Products below float's range, flushed: 2^-126 each.  And the
      --  CPU's own error: gamma (Terms + 1) of float, its sums of floats in
      --  order (Matmul, Matmul_Backward_Weights), or 2^-24 for
      --  Matmul_Backward_Input's sum in double rounded once.
      function Bound
        (Op : Operation; Terms : Positive; Sum : Long_Float)
        return Long_Float
      is
         U      : constant Long_Float := 2.0 ** (-24);

         function Gamma (N : Positive) return Long_Float is
           (Long_Float (N) * U / (1.0 - Long_Float (N) * U));

         T      : constant Long_Float := Sum * (1.0 + 2.0 * Gamma (Terms + 1));
         Blocks : constant Positive :=
           (Positive'Min (Terms, Split_Terms) + 7) / 8;
         Inputs : constant Long_Float := 3.0 * 2.0 ** (-22) + 2.0 ** (-31);
         Adding : constant Long_Float :=
           4.0 * 2.0 ** (-20)
           + Gamma (Blocks + 1) * (1.0 + 2.0 ** (-8))
           + (if Terms > Split_Terms then 2.0 ** (-23) + 2.0 ** (-40)
              else 0.0);
         Flush  : constant Long_Float :=
           Long_Float (3 * (Terms + 8) + 2) * 2.0 ** (-126);
         CPU    : constant Long_Float :=
           (if Op = Input then 2.0 ** (-24) + 2.0 ** (-40)
            else Gamma (Terms + 1));
      begin
         return (Inputs + Adding + CPU) * T + Flush
           + Long_Float (Terms + 2) * 2.0 ** (-149);
      end Bound;

      --  One case: the CPU's result, the sizes (the exact GPU kernels on
      --  the factors' magnitudes, sums of positive terms, within gamma of
      --  exact), then TF32x3 against the CPU's, element by element.
      procedure Run_Case
        (Label : String; Op : Operation; WM, X, Y, C0 : Matrix;
         Out_Rows, Out_Cols, Terms : Positive)
      is
         Want  : constant Matrix_Access :=
           On_CPU (Op, WM, X, Y, C0, Out_Rows, Out_Cols);
         Sizes : constant Matrix_Access :=
           On_GPU (Op, Exact, Magnitudes (WM).all, Magnitudes (X).all,
                   Magnitudes (Y).all, Magnitudes (C0, Floored => False).all,
                   Out_Rows, Out_Cols);
      begin
         Cases := Cases + 1;
         for How in TF32x3 .. TF32x3 loop
            declare
               Got   : constant Matrix_Access :=
                 On_GPU (Op, How, WM, X, Y, C0, Out_Rows, Out_Cols);
               Over  : Natural := 0;
               Worst : Long_Float := 0.0;
               Err2, Ref2 : Long_Float := 0.0;
            begin
               for I in Want'Range (1) loop
                  for J in Want'Range (2) loop
                     declare
                        E : constant Long_Float :=
                          abs (Long_Float (Got (I, J))
                               - Long_Float (Want (I, J)));
                        B : constant Long_Float :=
                          Bound (Op, Terms, Long_Float (Sizes (I, J)));
                     begin
                        Err2 := Err2 + E * E;
                        Ref2 := Ref2 + Long_Float (Want (I, J)) ** 2;
                        Worst := Long_Float'Max (Worst, E / B);
                        if not (E <= B) then
                           Over := Over + 1;
                           if Over <= 3 then
                              Put_Line
                                ("over " & Label & " " & How'Image & " ("
                                 & Img (I) & ", " & Img (J) & ") gpu "
                                 & Hex (Bits (Got (I, J))) & " cpu "
                                 & Hex (Bits (Want (I, J))) & " bound"
                                 & B'Image);
                           end if;
                        end if;
                     end;
                  end loop;
               end loop;
               Put_Line
                 ("tf32 " & Label & " " & How'Image & " terms "
                  & Img (Terms) & " elements"
                  & Natural'Image (Want'Length (1) * Want'Length (2))
                  & " over" & Over'Image & " worst" & Worst'Image
                  & " rel_l2"
                  & Long_Float'Image
                      (Llamada.Math.Long_Sqrt (Err2)
                       / Long_Float'Max
                           (Llamada.Math.Long_Sqrt (Ref2), 1.0e-300)));
            end;
         end loop;
      end Run_Case;

      None : constant Matrix_Access := new Matrix (0 .. 0, 0 .. 0);

      procedure Forward_Case (Label : String; X, WM : Matrix) is
      begin
         Run_Case (Label, Forward, WM, X, None.all, None.all,
                   X'Length (1), WM'Length (1), WM'Length (2));
      end Forward_Case;

      procedure Input_Case (Label : String; DY, WM : Matrix) is
      begin
         Run_Case (Label, Input, WM, DY, None.all, None.all,
                   DY'Length (1), WM'Length (2), WM'Length (1));
      end Input_Case;

      procedure Weights_Case (Label : String; DW, DY, X : Matrix) is
      begin
         Run_Case (Label, Of_Weights, None.all, DY, X, DW,
                   DW'Length (1), DW'Length (2), DY'Length (1));
      end Weights_Case;

      --  The loss's gradient for 37 positions: logits of embedding rows
      --  (the classifier times each), the target the next token: p minus
      --  one-hot, rows summing to zero, the classifier's input gradient
      --  cancelling as in training.
      function Loss_Gradient return Matrix_Access is
         X      : constant Matrix_Access := Rows (Of_Dim, 37);
         G      : constant Matrix_Access := new Matrix (0 .. 36, 0 .. V - 1);
         Logits : constant Vector_Access := new Vector (0 .. V - 1);
         DL     : constant Vector_Access := new Vector (0 .. V - 1);
      begin
         for T in 0 .. 36 loop
            Llamada.Kernels.Matmul
              (Logits.all, Row (X.all, T).all, W.Classifier.all);
            Cross_Entropy_Backward (DL.all, Logits.all, Token (T + 1), 37);
            for J in DL'Range loop
               G (T, J) := DL (J);
            end loop;
         end loop;
         return G;
      end Loss_Gradient;

      Dim_37    : constant Matrix_Access := Rows (Of_Dim, 37);
      Dim_256   : constant Matrix_Access := Rows (Of_Dim, 256);
      Hidden_37 : constant Matrix_Access := Rows (Of_Hidden, 37);
      Vocab_37  : constant Matrix_Access := Rows (Of_Vocab, 37);
   begin
      Llamada.GPU.Open;
      if not Has_Tensor_Cores then
         raise Llamada.CUDA.No_GPU with
           "no TF32 tensor cores (compute capability below 8.0)";
      end if;
      Create (Space);

      --  The layers' shapes, from the weights, 37 positions and 256.
      Forward_Case ("forward.wq", Dim_37.all, LW.Wq.all);
      Forward_Case ("forward.wq.256", Dim_256.all, LW.Wq.all);
      Forward_Case ("forward.w1", Dim_37.all, LW.W1.all);
      Forward_Case ("forward.w2", Hidden_37.all, LW.W2.all);
      Forward_Case ("forward.classifier", Dim_37.all, W.Classifier.all);
      Input_Case ("input.wq", Dim_37.all, LW.Wq.all);
      Input_Case ("input.w2", Dim_37.all, LW.W2.all);
      Input_Case ("input.w1", Hidden_37.all, LW.W1.all);
      Input_Case ("input.classifier", Vocab_37.all, W.Classifier.all);
      Input_Case ("input.classifier.loss", Loss_Gradient.all,
                  W.Classifier.all);
      Weights_Case ("weights.wq", Copy (LW.Wq.all).all, Dim_37.all,
                    Dim_37.all);
      Weights_Case ("weights.wq.256", Copy (LW.Wq.all).all, Dim_256.all,
                    Dim_256.all);
      Weights_Case ("weights.w1", Copy (LW.W1.all).all, Hidden_37.all,
                    Dim_37.all);
      Weights_Case ("weights.classifier", Copy (W.Classifier.all).all,
                    Vocab_37.all, Dim_37.all);

      --  Shapes no layer has: ragged in rows, columns and terms (tiles
      --  of 64 rows, 32 columns, 32 terms), with short sums, where one
      --  term left out is well over the bound; and sums split in chunks
      --  of Split_Terms, the last ragged.
      Forward_Case ("forward.ragged", Built (70, 41, 1).all,
                    Built (45, 41, 2).all);
      Input_Case ("input.ragged", Built (70, 41, 3).all,
                  Built (41, 45, 4).all);
      Weights_Case ("weights.ragged", Built (45, 41, 5).all,
                    Built (41, 45, 6).all, Built (41, 41, 7).all);
      Forward_Case ("forward.split", Built (3, 1500, 8).all,
                    Built (7, 1500, 9).all);
      Input_Case ("input.split", Built (5, 2100, 10).all,
                  Built (2100, 45, 11).all);
      Weights_Case ("weights.split", Built (9, 13, 12).all,
                    Built (1100, 9, 13).all, Built (1100, 13, 14).all);
      Put_Line ("tf32 cases" & Cases'Image);
   end Dump_TF32;

   procedure Dump_Forward
     (Path : String; C : Config; On_GPU : Boolean := False)
   is
      package Shape is new Llamada.Shapes (C);
      package Engine is new Llamada.Engine (Shape);
      package Train is new Llamada.Training (Engine);
      package Device is new Llamada.Device_Engine (Engine, Train);
      use Shape;

      procedure Put_Vocab is new Put_Array (Vocab_Index, Vocab_Array);
      function Fnv_Vocab is new Fnv_Of (Vocab_Index, Vocab_Array);

      W      : Engine.Weights;
      St     : Engine.Run_State;
      DW     : Train.Device_Weights;
      DS     : Device.Run_State;
      Logits : Engine.Vocab_Ref;  --  where the logits are left
   begin
      --  Through the typed engine and its own loader, as llamada runs; on
      --  the GPU, through Device_Engine, the weights copied there.
      Engine.Load (Path, W);
      if On_GPU then
         Llamada.GPU.Open;
         Train.Upload (W, DW, Llamada.GPU.Exact);
         Device.Allocate (DS);
         Logits := DS.Logits;
      else
         Engine.Allocate (St);
         Logits := St.Logits;
      end if;
      for Pos in Position loop
         declare
            --  A fixed sequence from integer arithmetic, identical in C;
            --  position 0 gets token 1, the BOS token.
            P     : constant Natural := Natural (Pos);
            Token : constant Natural := (P * 7919 + 1) mod C.Vocab_Size;
         begin
            if On_GPU then
               Device.Forward (DW, DS, Vocab_Index (Token), Pos);
            else
               Engine.Forward (W, St, Vocab_Index (Token), Pos);
            end if;
            Put_Line
              ("pos " & Img (P)
               & " token " & Img (Token)
               & " argmax " & Img (Engine.Sampling.Argmax (Logits.all))
               & " fnv " & Hex (Fnv_Vocab (Logits.all)));
            if P <= 2 or else P = C.Seq_Len - 1 then
               Put_Vocab ("logits.p" & Img (P), Logits.all);
            end if;
         end;
      end loop;
   end Dump_Forward;

   procedure Dump_Sequence
     (Path : String; C : Config; On_GPU : Boolean := False)
   is
      package Shape is new Llamada.Shapes (C);
      package Engine is new Llamada.Engine (Shape);
      package Train is new Llamada.Training (Engine);
      use Shape;

      Device : aliased Train.Device_Weights;
      On     : access constant Train.Device_Weights := null;

      procedure Put_Vocab is new Put_Array (Vocab_Index, Vocab_Array);
      function Fnv_Vocab is new Fnv_Of (Vocab_Index, Vocab_Array);
      procedure Add_Dim is new Fnv_Add (Dim_Index, Dim_Array);
      procedure Add_Hidden is new Fnv_Add (Hidden_Index, Hidden_Array);
      procedure Add_KV is new Fnv_Add (KV_Index, KV_Array);
      procedure Add_Att is new Fnv_Add (Att_Index, Att_Array);

      W   : Engine.Weights;
      A   : Train.Activations;
      Row : constant Engine.KV_Ref := new KV_Vector;  --  a cache row

      --  Sequence Seq: Length tokens, (P * Mul + 1) mod the vocabulary
      --  size at position P (so BOS at position 0), integer arithmetic
      --  that C repeats.
      procedure Run (Seq, Length, Mul : Positive) is
         Last   : constant Position := Position (Length - 1);
         Tokens : Train.Token_Sequence (Position'First .. Last);

         procedure Put_Hash (What : String; H : Unsigned_64) is
         begin
            Put_Line ("act " & Img (Seq) & " " & What & " fnv " & Hex (H));
         end Put_Hash;

         --  Each hash runs over positions Tokens'Range in order, each
         --  row in index order.
         function Dim_Hash (R : Train.Dim_Rows_Ref) return Unsigned_64 is
            H : Unsigned_64 := Fnv_Basis;
         begin
            for T in Tokens'Range loop
               Add_Dim (H, R (T));
            end loop;
            return H;
         end Dim_Hash;

         function Hidden_Hash
           (R : Train.Hidden_Rows_Ref) return Unsigned_64
         is
            H : Unsigned_64 := Fnv_Basis;
         begin
            for T in Tokens'Range loop
               Add_Hidden (H, R (T));
            end loop;
            return H;
         end Hidden_Hash;

         function Cache_Hash (M : Engine.Cache_Ref) return Unsigned_64 is
            H : Unsigned_64 := Fnv_Basis;
         begin
            for T in Tokens'Range loop
               for J in KV_Index loop
                  Row (J) := M (T, J);
               end loop;
               Add_KV (H, Row.all);
            end loop;
            return H;
         end Cache_Hash;

         --  Per position, each head's weights over positions 0 .. T.
         function Att_Hash (R : Train.Att_Rows_Ref) return Unsigned_64 is
            H : Unsigned_64 := Fnv_Basis;
         begin
            for T in Tokens'Range loop
               for Head in 0 .. C.N_Heads - 1 loop
                  declare
                     First : constant Att_Index :=
                       Att_Index (Head * C.Seq_Len);
                  begin
                     Add_Att
                       (H, R (T) (First .. First + Att_Index'Base (T)));
                  end;
               end loop;
            end loop;
            return H;
         end Att_Hash;
      begin
         for T in Tokens'Range loop
            Tokens (T) :=
              Vocab_Index ((Natural (T) * Mul + 1) mod C.Vocab_Size);
         end loop;
         Train.Forward (W, A, Tokens, On);
         if On /= null then
            Train.Download (A);  --  the activations kept on the GPU
         end if;

         Put_Line ("seq " & Img (Seq) & " length " & Img (Length));
         for L in Layer_Index loop
            declare
               LA  : Train.Layer_Activations renames A.Layers (L);
               Pre : constant String := "layer " & Img (Natural (L)) & " ";
            begin
               Put_Hash (Pre & "x", Dim_Hash (LA.X));
               Put_Hash (Pre & "xb_att", Dim_Hash (LA.Xb_Att));
               Put_Hash (Pre & "q", Dim_Hash (LA.Q));
               Put_Hash (Pre & "k", Cache_Hash (LA.Keys));
               Put_Hash (Pre & "v", Cache_Hash (LA.Values));
               Put_Hash (Pre & "att", Att_Hash (LA.Att));
               Put_Hash (Pre & "xb_out", Dim_Hash (LA.Xb_Out));
               Put_Hash (Pre & "x_mid", Dim_Hash (LA.X_Mid));
               Put_Hash (Pre & "xb_ffn", Dim_Hash (LA.Xb_FFN));
               Put_Hash (Pre & "hb", Hidden_Hash (LA.Hb));
               Put_Hash (Pre & "hb2", Hidden_Hash (LA.Hb2));
               Put_Hash (Pre & "h", Hidden_Hash (LA.H));
            end;
         end loop;
         Put_Hash ("final x_out", Dim_Hash (A.X_Out));
         Put_Hash ("final x_norm", Dim_Hash (A.X_Norm));

         for T in Tokens'Range loop
            declare
               P : constant Natural := Natural (T);
            begin
               Put_Line
                 ("pos " & Img (P)
                  & " token " & Img (Natural (Tokens (T)))
                  & " argmax "
                  & Img (Engine.Sampling.Argmax (A.Logits (T)))
                  & " fnv " & Hex (Fnv_Vocab (A.Logits (T))));
               if P <= 2 or else T = Last then
                  Put_Vocab ("logits.p" & Img (P), A.Logits (T));
               end if;
            end;
         end loop;
      end Run;
   begin
      Engine.Load (Path, W);
      Train.Allocate (A);
      if On_GPU then
         Llamada.GPU.Open;
         Train.Upload (W, Device, Llamada.GPU.Exact);
         On := Device'Access;
      end if;
      Run (1, C.Seq_Len, 7919);
      Run (2, Integer'Min (37, C.Seq_Len), 104_729);
   end Dump_Sequence;

   type Id_Array is array (Positive range <>) of Natural;

   --  Run each sequence of the file Sequences in turn: "seq <n>" and its
   --  ids, over as many lines as it takes, lines starting with # being
   --  comments.  Ids must be below Vocab, at most Max to a sequence.
   generic
      with procedure Run (Seq : Positive; Ids : Id_Array);
   procedure For_Each_Sequence (Sequences : String; Vocab, Max : Positive);

   procedure For_Each_Sequence (Sequences : String; Vocab, Max : Positive) is
      File  : File_Type;
      Ids   : Id_Array (1 .. Max);
      Count : Natural := 0;
      Seq   : Natural := 0;
      After_Seq : Boolean := False;

      procedure Flush is
      begin
         if Seq > 0 then
            if Count < 2 then
               raise Format_Error with
                 Sequences & ": sequence" & Img (Seq) & " is too short";
            end if;
            Run (Seq, Ids (1 .. Count));
         end if;
      end Flush;

      procedure Word (S : String) is
      begin
         if S = "seq" then
            Flush;
            After_Seq := True;
         elsif After_Seq then
            Seq := Positive'Value (S);
            Count := 0;
            After_Seq := False;
         elsif Seq = 0 or else Count = Ids'Last
           or else Natural'Value (S) >= Vocab
         then
            raise Format_Error with
              Sequences & ": bad token or sequence at """ & S & """";
         else
            Count := Count + 1;
            Ids (Count) := Natural'Value (S);
         end if;
      end Word;
   begin
      Open (File, In_File, Sequences);
      while not End_Of_File (File) loop
         declare
            Line  : constant String := Get_Line (File);
            First : Natural := 0;
         begin
            if Line'Length = 0 or else Line (Line'First) /= '#' then
               for K in Line'Range loop
                  if Line (K) /= ' ' and then First = 0 then
                     First := K;
                  end if;
                  if First /= 0
                    and then (K = Line'Last or else Line (K + 1) = ' ')
                  then
                     Word (Line (First .. K));
                     First := 0;
                  end if;
               end loop;
            end if;
         end;
      end loop;
      Close (File);
      Flush;
   end For_Each_Sequence;

   procedure Dump_Loss
     (Path : String; C : Config; Sequences : String)
   is
      package Shape is new Llamada.Shapes (C);
      package Engine is new Llamada.Engine (Shape);
      package Train is new Llamada.Training (Engine);
      use Shape;

      V   : constant Positive := C.Vocab_Size;
      W   : Engine.Weights;
      A   : Train.Activations;
      Row : constant Engine.Vocab_Ref := new Vocab_Vector;

      procedure Put_Case (Name : String; Target : Natural) is
      begin
         Put_Line
           ("xent " & Name & " n " & Img (V) & " "
            & Dec (Cross_Entropy (Row.all, Vocab_Index (Target))));
      end Put_Case;

      procedure Put_Row (Name : String; R : Vocab_Array) is
         use Ada.Strings.Unbounded;
         Line : Unbounded_String;
      begin
         for J in R'Range loop
            if Natural (J - R'First) mod 8 = 0 then
               Line := To_Unbounded_String
                 (Name & "[" & Img (Natural (J - R'First)) & "]");
            end if;
            Append (Line, " " & Dec (R (J)));
            if Natural (J - R'First) mod 8 = 7 or else J = R'Last then
               Put_Line (To_String (Line));
            end if;
         end loop;
      end Put_Row;

      --  Sequence Seq: inputs Ids (1 .. N), targets Ids (2 .. N + 1).
      procedure Run (Seq : Positive; Ids : Id_Array) is
         N       : constant Positive := Ids'Length - 1;
         Last    : constant Position := Position (N - 1);
         Inputs  : Train.Token_Sequence (Position'First .. Last);
         Targets : Train.Token_Sequence (Position'First .. Last);
         Losses  : Train.Position_Values (Position'First .. Last);
         Mean    : Real;
      begin
         for T in Inputs'Range loop
            Inputs (T) := Vocab_Index (Ids (Ids'First + Natural (T)));
            Targets (T) := Vocab_Index (Ids (Ids'First + Natural (T) + 1));
         end loop;
         Train.Forward (W, A, Inputs);
         Train.Loss (A, Targets, Losses, Mean);

         Put_Line ("seq " & Img (Seq) & " length " & Img (N));
         Put_Row ("logits.p0", A.Logits (Position'First));
         Put_Row ("logits.p" & Img (N - 1), A.Logits (Last));
         for T in Losses'Range loop
            Put_Line ("loss.p" & Img (Natural (T)) & " " & Dec (Losses (T)));
         end loop;
         Put_Line ("loss mean " & Dec (Mean));
      end Run;

      procedure Read_Sequences is new For_Each_Sequence (Run);
   begin
      Engine.Load (Path, W);
      Train.Allocate (A);

      --  Rows of the token embedding read as one flat array, V floats from
      --  element K * V on, scaled by 1, 2 ** 8 and 2 ** 12 (exact), so the
      --  softmax goes from nearly flat to peaked; against the first, last
      --  and middle index and those of the smallest and largest value.
      for K in 0 .. 1 loop
         for S of Natural_List'(0, 8, 12) loop
            declare
               Scale  : constant Real := 2.0 ** S;
               Prefix : constant String :=
                 "slice" & Img (K) & ".x" & Img (Natural'(2 ** S));
               Low    : Vocab_Index := Vocab_Index'First;
               High   : Vocab_Index := Vocab_Index'First;
            begin
               for J in Vocab_Index loop
                  declare
                     E : constant Natural := K * V + Natural (J);
                  begin
                     Row (J) := W.Token_Embedding
                       (Vocab_Index (E / C.Dim), Dim_Index (E mod C.Dim))
                       * Scale;
                  end;
                  if Row (J) < Row (Low) then
                     Low := J;
                  end if;
                  if Row (J) > Row (High) then
                     High := J;
                  end if;
               end loop;
               Put_Case (Prefix & ".first", 0);
               Put_Case (Prefix & ".last", V - 1);
               Put_Case (Prefix & ".middle", V / 2);
               Put_Case (Prefix & ".argmin", Natural (Low));
               Put_Case (Prefix & ".argmax", Natural (High));
            end;
         end loop;
      end loop;

      --  Hand-built rows: all equal (log V), one value far above the rest
      --  (a loss of about 0, or about 100), and a tie for the largest.
      for J in Vocab_Index loop
         Row (J) := 0.0;
      end loop;
      Put_Case ("equal.first", 0);
      Put_Case ("equal.last", V - 1);
      Row (7) := 100.0;
      Put_Case ("dominant.hit", 7);
      Put_Case ("dominant.miss", 8);
      Row (7) := 0.0;
      Row (3) := 50.0;
      Row (9) := 50.0;
      Put_Case ("tie.first", 3);
      Put_Case ("tie.second", 9);
      Put_Case ("tie.other", 0);

      --  Through the Natural instance, with arrays away from index 0: one
      --  element (a loss of exactly 0), and layer 0's first W1 row times
      --  2 ** 8 against its fourth element.
      declare
         One : constant Vector_Access := new Vector (4 .. 4);
         Big : constant Vector_Access := new Vector (5 .. 4 + C.Dim);
      begin
         One (4) := 3.5;
         Put_Line
           ("xent natural.single n 1 " & Dec (Cross_Entropy (One.all, 4)));
         for J in Dim_Index loop
            Big (5 + Natural (J)) := 256.0
              * W.Layers (Layer_Index'First).W1 (Hidden_Index'First, J);
         end loop;
         Put_Line
           ("xent natural.w1row n " & Img (C.Dim) & " "
            & Dec (Cross_Entropy (Big.all, 5 + 3)));
      end;

      Read_Sequences (Sequences, V, C.Seq_Len + 1);
   end Dump_Loss;

   procedure Dump_Gradients
     (Path      : String;
      C         : Config;
      Sequences : String;
      Prefix    : String;
      On_GPU    : Boolean := False;
      How       : Llamada.GPU.Precision := Llamada.GPU.Exact)
   is
      use type Llamada.GPU.Precision;
      package Shape is new Llamada.Shapes (C);
      package Engine is new Llamada.Engine (Shape);
      package Train is new Llamada.Training (Engine);
      use Shape;

      W      : Engine.Weights;
      G      : Engine.Weights;
      A      : Train.Activations;
      B      : Train.Backward_State;
      Device : aliased Train.Device_Weights;
      DG     : aliased Train.Device_Gradients;  --  the matrices' gradients
      On     : access constant Train.Device_Weights := null;

      procedure Put_Vocab is new Put_Case (Vocab_Index, Vocab_Array);

      procedure Write (File_Name : String; X : Engine.Weights)
        renames Engine.Write_Tensors;

      --  Sequence Seq: inputs Ids (1 .. N), targets Ids (2 .. N + 1).
      procedure Run (Seq : Positive; Ids : Id_Array) is
         N       : constant Positive := Ids'Length - 1;
         Last    : constant Position := Position (N - 1);
         Inputs  : Train.Token_Sequence (Position'First .. Last);
         Targets : Train.Token_Sequence (Position'First .. Last);
         Losses  : Train.Position_Values (Position'First .. Last);
         Mean    : Real;
         Name    : constant String := "s" & Img (Seq);
      begin
         for T in Inputs'Range loop
            Inputs (T) := Vocab_Index (Ids (Ids'First + Natural (T)));
            Targets (T) := Vocab_Index (Ids (Ids'First + Natural (T) + 1));
         end loop;
         Train.Forward (W, A, Inputs, On);
         if On /= null then
            Train.Download (A);  --  for the logits printed below
         end if;
         Train.Loss (A, Targets, Losses, Mean);
         if On = null then
            Train.Backward (W, A, Inputs, Targets, G, B);
         else
            Train.Backward
              (W, A, Inputs, Targets, G, B, On => On, DG => DG'Access);
            Train.Download (DG, G, A.Device);
         end if;
         Put_Line ("seq " & Img (Seq) & " length " & Img (N)
                   & " loss " & Dec (Mean));
         Put_Vocab ("logits." & Name & ".p0", A.Logits (Position'First));
         Put_Vocab ("logits." & Name & ".p" & Img (N - 1), A.Logits (Last));
         Write (Prefix & ".seq" & Img (Seq) & ".bin", G);
      end Run;

      procedure Read_Sequences is new For_Each_Sequence (Run);
   begin
      Engine.Load (Path, W);
      Train.Allocate (A);
      Train.Allocate (B);
      Train.Allocate_Gradients (W, G);
      if On_GPU then
         Llamada.GPU.Open;
         if How /= Llamada.GPU.Exact
           and then not Llamada.GPU.Has_Tensor_Cores
         then
            raise Llamada.CUDA.No_GPU with
              "no TF32 tensor cores (compute capability below 8.0)";
         end if;
         Train.Upload (W, Device, How);
         Train.Allocate (W, DG);
         On := Device'Access;
      end if;
      Read_Sequences (Sequences, C.Vocab_Size, C.Seq_Len + 1);
   end Dump_Gradients;

   procedure Dump_Optimizer
     (Path : String; C : Config; Sequences, Dir : String)
   is
      package Shape is new Llamada.Shapes (C);
      package Engine is new Llamada.Engine (Shape);
      package Train is new Llamada.Training (Engine);
      use Shape;

      function Bits64 is new Ada.Unchecked_Conversion
        (Long_Float, Unsigned_64);
      procedure Write (File_Name : String; X : Engine.Weights)
        renames Engine.Write_Tensors;

      W, G1, G2 : Engine.Weights;
      A         : Train.Activations;
      B         : Train.Backward_State;
      S         : Train.Optimizer_State;
      Settings  : constant Train.AdamW_Settings := (others => <>);
      Defaults  : constant Train.Schedule := (others => <>);
      Last      : Id_Array (1 .. C.Seq_Len + 1);
      Count     : Natural := 0;
      Norm      : Long_Float;

      --  Forward, loss and backward over Ids, adding into Into.
      procedure Gradient (Ids : Id_Array; Into : Engine.Weights) is
         N       : constant Positive := Ids'Length - 1;
         Final   : constant Position := Position (N - 1);
         Inputs  : Train.Token_Sequence (Position'First .. Final);
         Targets : Train.Token_Sequence (Position'First .. Final);
      begin
         for T in Inputs'Range loop
            Inputs (T) := Vocab_Index (Ids (Ids'First + Natural (T)));
            Targets (T) := Vocab_Index (Ids (Ids'First + Natural (T) + 1));
         end loop;
         Train.Forward (W, A, Inputs);
         Train.Backward (W, A, Inputs, Targets, Into, B);
      end Gradient;

      procedure Run (Seq : Positive; Ids : Id_Array) is
         pragma Unreferenced (Seq);
      begin
         Gradient (Ids, G1);
         Count := Ids'Length;
         Last (1 .. Count) := Ids;
      end Run;

      procedure Read_Sequences is new For_Each_Sequence (Run);

      procedure Put_Schedule (Name : String; Sch : Train.Schedule) is
         Iters : constant array (1 .. 11) of Natural :=
           (0, 1, 500, 999, 1000, 1001, 50_500, 99_999, 100_000, 100_001,
            150_000);
      begin
         for It of Iters loop
            Put_Line ("lr " & Name & " " & Img (It) & " "
                      & Hex (Bits64 (Train.Learning_Rate (Sch, It))));
         end loop;
      end Put_Schedule;

      procedure Put_State (Step : Positive) is
         Name : constant String := Dir & "/step" & Img (Step);
      begin
         Write (Name & ".p.bin", W);
         Write (Name & ".m.bin", S.M);
         Write (Name & ".v.bin", S.V);
      end Put_State;

      LR : Long_Float;
   begin
      Engine.Load (Path, W);
      Train.Allocate (A);
      Train.Allocate (B);
      Train.Allocate_Gradients (W, G1);
      Train.Allocate_Gradients (W, G2);
      Train.Allocate (W, S);

      --  train.py's schedule, as it is and with a minimum learning rate.
      Put_Schedule ("default", Defaults);
      Put_Schedule ("min_lr", (Min_LR => 5.0E-5, others => <>));

      --  The first gradient: every sequence of the file, added together,
      --  clipped at train.py's 1.0; step 1 at iteration 0, where the
      --  learning rate is 0 and only the moments move.
      Read_Sequences (Sequences, C.Vocab_Size, C.Seq_Len + 1);
      Write (Dir & "/g1_raw.bin", G1);
      Train.Clip_Gradients (G1, 1.0, Norm);
      Put_Line ("clip 1 max 1 norm " & Hex (Bits64 (Norm)));
      Write (Dir & "/g1.bin", G1);
      LR := Train.Learning_Rate (Defaults, 0);
      Train.Step (W, G1, S, LR, Settings);
      Put_Line ("step 1 lr " & Hex (Bits64 (LR)));
      Put_State (1);

      --  The second: the last sequence's, at the weights now, clipped at
      --  1000, which it doesn't reach; step 2 at iteration 1500.
      Gradient (Last (1 .. Count), G2);
      Write (Dir & "/g2_raw.bin", G2);
      Train.Clip_Gradients (G2, 1000.0, Norm);
      Put_Line ("clip 2 max 1000 norm " & Hex (Bits64 (Norm)));
      Write (Dir & "/g2.bin", G2);
      LR := Train.Learning_Rate (Defaults, 1500);
      Train.Step (W, G2, S, LR, Settings);
      Put_Line ("step 2 lr " & Hex (Bits64 (LR)));
      Put_State (2);
   end Dump_Optimizer;

   procedure Dump_Backward (Path : String; C : Config) is
      package Shape is new Llamada.Shapes (C);
      package Engine is new Llamada.Engine (Shape);
      use Shape;

      D  : constant Positive := C.Dim;
      V  : constant Positive := C.Vocab_Size;
      W  : Engine.Weights;
      L0 : constant Layer_Index := Layer_Index'First;

      procedure Put_Dim is new Put_Case (Dim_Index, Dim_Array);
      procedure Put_Hidden is new Put_Case (Hidden_Index, Hidden_Array);
      procedure Put_Vocab is new Put_Case (Vocab_Index, Vocab_Array);
      procedure Put_KV is new Put_Case (KV_Index, KV_Array);
      procedure Put_Natural is new Put_Case (Natural, Vector);

      --  The token embedding read as one flat array, as torch_ref.py's E.
      function Flat (E : Natural) return Real is
        (W.Token_Embedding (Vocab_Index (E / D), Dim_Index (E mod D)));

      --  A (k) := Flat (Off + k) * Scale, Scale a power of two (exact).
      generic
         type Index is range <>;
         type Array_Type is array (Index range <>) of Real;
      procedure Fill (A : out Array_Type; Off : Natural; Scale : Real);

      procedure Fill (A : out Array_Type; Off : Natural; Scale : Real) is
      begin
         for J in A'Range loop
            A (J) := Flat (Off + Natural (J - A'First)) * Scale;
         end loop;
      end Fill;

      procedure Fill_Dim is new Fill (Dim_Index, Dim_Array);
      procedure Fill_Hidden is new Fill (Hidden_Index, Hidden_Array);
      procedure Fill_KV is new Fill (KV_Index, KV_Array);
      procedure Fill_Vocab is new Fill (Vocab_Index, Vocab_Array);
      procedure Fill_Natural is new Fill (Natural, Vector);

      Dim_Row    : constant Engine.Dim_Ref := new Dim_Vector;
      Hidden_Row : constant Engine.Hidden_Ref := new Hidden_Vector;
   begin
      Engine.Load (Path, W);

      --  Matmul_Backward_Input, DX = W' G: Wq through the Natural instance
      --  with every array away from index 0, then every weight shape.
      declare
         Wn : constant Matrix_Access := new Matrix (3 .. 2 + D, 5 .. 4 + D);
         G  : constant Vector_Access := new Vector (2 .. 1 + D);
         DX : constant Vector_Access := new Vector (7 .. 6 + D);
      begin
         for I in 0 .. D - 1 loop
            for J in 0 .. D - 1 loop
               Wn (3 + I, 5 + J) :=
                 W.Layers (L0).Wq (Dim_Index (I), Dim_Index (J));
            end loop;
         end loop;
         Fill_Natural (G.all, 1000, 64.0);
         Matmul_Backward_Input (DX.all, G.all, Wn.all);
         Put_Natural ("mbi.nat", DX.all);
      end;
      declare
         G  : constant Engine.Dim_Ref := new Dim_Vector;
         GK : constant Engine.KV_Ref := new KV_Vector;
         GH : constant Engine.Hidden_Ref := new Hidden_Vector;
         GV : constant Engine.Vocab_Ref := new Vocab_Vector;
      begin
         Fill_Dim (G.all, 6000, 64.0);
         Matmul_Backward_Input (Dim_Row.all, G.all, W.Layers (L0).Wq.all);
         Put_Dim ("mbi.wq", Dim_Row.all);
         Fill_KV (GK.all, 2000, 64.0);
         Matmul_Backward_Input (Dim_Row.all, GK.all, W.Layers (L0).Wk.all);
         Put_Dim ("mbi.wk", Dim_Row.all);
         Fill_Hidden (GH.all, 3000, 64.0);
         Matmul_Backward_Input (Dim_Row.all, GH.all, W.Layers (L0).W1.all);
         Put_Dim ("mbi.w1", Dim_Row.all);
         Fill_Dim (G.all, 4000, 64.0);
         Matmul_Backward_Input (Hidden_Row.all, G.all, W.Layers (L0).W2.all);
         Put_Hidden ("mbi.w2", Hidden_Row.all);
         Fill_Vocab (GV.all, 5000, 64.0);
         Matmul_Backward_Input (Dim_Row.all, GV.all, W.Classifier.all);
         Put_Dim ("mbi.cls", Dim_Row.all);
      end;

      --  Matmul_Backward_Weights, called twice from a copy of the weights
      --  (not from zero, so "+=" shows), for chosen rows.
      declare
         DW : constant Engine.Dim_Dim_Ref :=
           new Dim_Dim_Matrix (Dim_Index, Dim_Index);
         G1 : constant Engine.Dim_Ref := new Dim_Vector;
         X1 : constant Engine.Dim_Ref := new Dim_Vector;
         G2 : constant Engine.Dim_Ref := new Dim_Vector;
         X2 : constant Engine.Dim_Ref := new Dim_Vector;
      begin
         DW.all := W.Layers (L0).Wq.all;
         Fill_Dim (G1.all, 7000, 64.0);
         Fill_Dim (X1.all, 8000, 16.0);
         Fill_Dim (G2.all, 9000, 64.0);
         Fill_Dim (X2.all, 10000, 16.0);
         Matmul_Backward_Weights (DW.all, G1.all, X1.all);
         Matmul_Backward_Weights (DW.all, G2.all, X2.all);
         for R of Natural_List'(0, 1, D - 1) loop
            for J in Dim_Index loop
               Dim_Row (J) := DW (Dim_Index (R), J);
            end loop;
            Put_Dim ("mbw.wq.r" & Img (R), Dim_Row.all);
         end loop;
      end;
      declare
         DW : constant Engine.Dim_Hidden_Ref :=
           new Dim_Hidden_Matrix (Dim_Index, Hidden_Index);
         G1 : constant Engine.Dim_Ref := new Dim_Vector;
         X1 : constant Engine.Hidden_Ref := new Hidden_Vector;
         G2 : constant Engine.Dim_Ref := new Dim_Vector;
         X2 : constant Engine.Hidden_Ref := new Hidden_Vector;
      begin
         DW.all := W.Layers (L0).W2.all;
         Fill_Dim (G1.all, 11000, 64.0);
         Fill_Hidden (X1.all, 13000, 16.0);
         Fill_Dim (G2.all, 12000, 64.0);
         Fill_Hidden (X2.all, 14000, 16.0);
         Matmul_Backward_Weights (DW.all, G1.all, X1.all);
         Matmul_Backward_Weights (DW.all, G2.all, X2.all);
         for R of Natural_List'(0, D - 1) loop
            for J in Hidden_Index loop
               Hidden_Row (J) := DW (Dim_Index (R), J);
            end loop;
            Put_Hidden ("mbw.w2.r" & Img (R), Hidden_Row.all);
         end loop;
      end;
      declare
         DW : constant Engine.Vocab_Dim_Ref :=
           new Vocab_Dim_Matrix (Vocab_Index, Dim_Index);
         G1 : constant Engine.Vocab_Ref := new Vocab_Vector;
         X1 : constant Engine.Dim_Ref := new Dim_Vector;
         G2 : constant Engine.Vocab_Ref := new Vocab_Vector;
         X2 : constant Engine.Dim_Ref := new Dim_Vector;
      begin
         DW.all := W.Classifier.all;
         Fill_Vocab (G1.all, 20000, 64.0);
         Fill_Dim (X1.all, 15000, 16.0);
         Fill_Vocab (G2.all, 60000, 64.0);
         Fill_Dim (X2.all, 16000, 16.0);
         Matmul_Backward_Weights (DW.all, G1.all, X1.all);
         Matmul_Backward_Weights (DW.all, G2.all, X2.all);
         for R of Natural_List'(0, 1, V - 1) loop
            for J in Dim_Index loop
               Dim_Row (J) := DW (Vocab_Index (R), J);
            end loop;
            Put_Dim ("mbw.cls.r" & Img (R), Dim_Row.all);
         end loop;
      end;
      declare
         DW : constant Matrix_Access := new Matrix (2 .. 5, 3 .. 10);
         G1 : constant Vector_Access := new Vector (1 .. 4);
         X1 : constant Vector_Access := new Vector (4 .. 11);
         G2 : constant Vector_Access := new Vector (1 .. 4);
         X2 : constant Vector_Access := new Vector (4 .. 11);
         R  : constant Vector_Access := new Vector (0 .. 7);
      begin
         for I in 0 .. 3 loop
            for J in 0 .. 7 loop
               DW (2 + I, 3 + J) :=
                 W.Layers (L0).Wq (Dim_Index (I), Dim_Index (J));
            end loop;
         end loop;
         Fill_Natural (G1.all, 17000, 64.0);
         Fill_Natural (X1.all, 17100, 16.0);
         Fill_Natural (G2.all, 17200, 64.0);
         Fill_Natural (X2.all, 17300, 16.0);
         Matmul_Backward_Weights (DW.all, G1.all, X1.all);
         Matmul_Backward_Weights (DW.all, G2.all, X2.all);
         for I in 0 .. 3 loop
            for J in 0 .. 7 loop
               R (J) := DW (2 + I, 3 + J);
            end loop;
            Put_Natural ("mbw.nat.r" & Img (I), R.all);
         end loop;
      end;

      --  RMS_Norm_Backward: twice with one input (DWeight accumulates from
      --  the FFN norm's weights), then a row small enough that epsilon
      --  dominates, then the Natural instance away from index 0.
      declare
         X  : constant Engine.Dim_Ref := new Dim_Vector;
         G  : constant Engine.Dim_Ref := new Dim_Vector;
         DW : constant Engine.Dim_Ref := new Dim_Vector;
      begin
         Fill_Dim (X.all, 18000, 16.0);
         DW.all := W.Layers (L0).RMS_FFN.all;
         Fill_Dim (G.all, 18500, 64.0);
         RMS_Norm_Backward
           (Dim_Row.all, DW.all, G.all, X.all, W.Layers (L0).RMS_Att.all);
         Put_Dim ("rmsb.dim.dx1", Dim_Row.all);
         Fill_Dim (G.all, 19000, 64.0);
         RMS_Norm_Backward
           (Dim_Row.all, DW.all, G.all, X.all, W.Layers (L0).RMS_Att.all);
         Put_Dim ("rmsb.dim.dx2", Dim_Row.all);
         Put_Dim ("rmsb.dim.dw", DW.all);

         Fill_Dim (X.all, 19500, 2.0 ** (-12));
         for E of DW.all loop
            E := 0.0;
         end loop;
         Fill_Dim (G.all, 20000, 64.0);
         RMS_Norm_Backward
           (Dim_Row.all, DW.all, G.all, X.all, W.Layers (L0).RMS_Att.all);
         Put_Dim ("rmsb.small.dx", Dim_Row.all);
         Put_Dim ("rmsb.small.dw", DW.all);
      end;
      declare
         X  : constant Vector_Access := new Vector (3 .. 2 + D);
         G  : constant Vector_Access := new Vector (5 .. 4 + D);
         Wt : constant Vector_Access := new Vector (2 .. 1 + D);
         DX : constant Vector_Access := new Vector (7 .. 6 + D);
         DW : constant Vector_Access := new Vector (1 .. D);
      begin
         Fill_Natural (X.all, 21000, 16.0);
         Fill_Natural (G.all, 21500, 64.0);
         for J in 0 .. D - 1 loop
            Wt (2 + J) := W.Layers (L0).RMS_FFN (Dim_Index (J));
            DW (1 + J) := W.Layers (L0).RMS_Att (Dim_Index (J));
         end loop;
         RMS_Norm_Backward (DX.all, DW.all, G.all, X.all, Wt.all);
         Put_Natural ("rmsb.nat.dx", DX.all);
         Put_Natural ("rmsb.nat.dw", DW.all);
      end;

      --  Cross_Entropy_Backward, for means over 256 and 37 positions:
      --  embedding rows scaled from flat to sharply peaked (the target at
      --  the first index, the last, and the largest value, where p - 1
      --  cancels), a tie, then the Natural instance.
      declare
         Z    : constant Engine.Vocab_Ref := new Vocab_Vector;
         DZ   : constant Engine.Vocab_Ref := new Vocab_Vector;
         High : Vocab_Index := Vocab_Index'First;
      begin
         Fill_Vocab (Z.all, 0, 1.0);
         Cross_Entropy_Backward (DZ.all, Z.all, Vocab_Index'First, 256);
         Put_Vocab ("ceb.x1.first", DZ.all);
         Fill_Vocab (Z.all, 0, 256.0);
         Cross_Entropy_Backward (DZ.all, Z.all, Vocab_Index'Last, 37);
         Put_Vocab ("ceb.x256.last", DZ.all);
         Fill_Vocab (Z.all, V, 4096.0);
         for J in Vocab_Index loop
            if Z (J) > Z (High) then
               High := J;
            end if;
         end loop;
         Cross_Entropy_Backward (DZ.all, Z.all, High, 256);
         Put_Vocab ("ceb.x4096.argmax", DZ.all);
         for E of Z.all loop
            E := 0.0;
         end loop;
         Z (3) := 50.0;
         Z (9) := 50.0;
         Cross_Entropy_Backward (DZ.all, Z.all, 3, 37);
         Put_Vocab ("ceb.tie", DZ.all);
      end;
      declare
         Z     : constant Vector_Access := new Vector (4 .. 3 + D);
         DZ    : constant Vector_Access := new Vector (6 .. 5 + D);
         One   : constant Vector_Access := new Vector (2 .. 2);
         D_One : constant Vector_Access := new Vector (9 .. 9);
      begin
         for J in 0 .. D - 1 loop
            Z (4 + J) := 256.0
              * W.Layers (L0).W1 (Hidden_Index'First, Dim_Index (J));
         end loop;
         Cross_Entropy_Backward (DZ.all, Z.all, 4 + 3, 1);
         Put_Natural ("ceb.nat", DZ.all);
         One (2) := 3.5;
         Cross_Entropy_Backward (D_One.all, One.all, 2, 1);
         Put_Natural ("ceb.single", D_One.all);
      end;

      --  SwiGLU_Backward: gates from the embedding at two scales, the
      --  wider reaching past -88.7, where expf (-x) overflows, then the
      --  Natural instance away from index 0 with gates picked out to 1000
      --  either way.
      declare
         Hb   : constant Engine.Hidden_Ref := new Hidden_Vector;
         Hb2  : constant Engine.Hidden_Ref := new Hidden_Vector;
         DH   : constant Engine.Hidden_Ref := new Hidden_Vector;
         DHb  : constant Engine.Hidden_Ref := new Hidden_Vector;
         DHb2 : constant Engine.Hidden_Ref := new Hidden_Vector;

         procedure Run (Name : String; Scale : Real) is
         begin
            Fill_Hidden (Hb.all, 22000, Scale);
            Fill_Hidden (Hb2.all, 23000, 16.0);
            Fill_Hidden (DH.all, 24000, 64.0);
            SwiGLU_Backward (DHb.all, DHb2.all, DH.all, Hb.all, Hb2.all);
            Put_Hidden (Name & ".dhb", DHb.all);
            Put_Hidden (Name & ".dhb2", DHb2.all);
         end Run;
      begin
         Run ("swb.x16", 16.0);
         Run ("swb.x256", 256.0);
      end;
      declare
         Gates : constant array (1 .. 24) of Real :=
           (-1000.0, -150.0, -103.5, -100.0, -88.8, -88.7, -87.5, -50.0,
            -20.0, -5.0, -1.0, -1.0E-7, 0.0, 1.0E-30, 0.5, 1.0, 5.0, 20.0,
            50.0, 88.7, 88.8, 100.0, 150.0, 1000.0);
         Hb   : constant Vector_Access := new Vector (3 .. 26);
         Hb2  : constant Vector_Access := new Vector (5 .. 28);
         DH   : constant Vector_Access := new Vector (2 .. 25);
         DHb  : constant Vector_Access := new Vector (7 .. 30);
         DHb2 : constant Vector_Access := new Vector (4 .. 27);
      begin
         for K in Gates'Range loop
            Hb (2 + K) := Gates (K);
         end loop;
         Fill_Natural (Hb2.all, 26000, 16.0);
         Fill_Natural (DH.all, 26100, 64.0);
         SwiGLU_Backward (DHb.all, DHb2.all, DH.all, Hb.all, Hb2.all);
         Put_Natural ("swb.nat.dhb", DHb.all);
         Put_Natural ("swb.nat.dhb2", DHb2.all);
      end;

      --  Rope_Backward: the typed instance at the first, second, eighth and
      --  last position (the first turns nothing), then the Natural
      --  instance with head size 8 and K shorter than Q, away from index 0.
      declare
         DQ : constant Engine.Dim_Ref := new Dim_Vector;
         DK : constant Engine.KV_Ref := new KV_Vector;
      begin
         for P of Natural_List'(0, 1, 7, C.Seq_Len - 1) loop
            Fill_Dim (DQ.all, 27000, 64.0);
            Fill_KV (DK.all, 28000, 64.0);
            Rope_Backward (DQ.all, DK.all, P, Shape.Head_Size);
            Put_Dim ("rb.p" & Img (P) & ".dq", DQ.all);
            Put_KV ("rb.p" & Img (P) & ".dk", DK.all);
         end loop;
      end;
      declare
         DQ : constant Vector_Access := new Vector (3 .. 34);
         DK : constant Vector_Access := new Vector (5 .. 20);
      begin
         for P of Natural_List'(3, C.Seq_Len - 1) loop
            Fill_Natural (DQ.all, 29000, 64.0);
            Fill_Natural (DK.all, 29100, 64.0);
            Rope_Backward (DQ.all, DK.all, P, 8);
            Put_Natural ("rb.nat.p" & Img (P) & ".dq", DQ.all);
            Put_Natural ("rb.nat.p" & Img (P) & ".dk", DK.all);
         end loop;
      end;

      --  Attention_Backward, several calls into the same key and value
      --  gradients (filled from the embedding first, so "+=" shows), each
      --  call with its own query, output gradient and weights.  The weights
      --  are built with float operations Python repeats exactly: each
      --  head's span 0 .. Pos holds squares of embedding values plus 1/64,
      --  over their running sum, and past Pos holds 1000, which a kernel
      --  reading there would show.  The typed instance at the last
      --  position, the eighth and the first (where the one weight is 1, so
      --  ds and the query's gradient are 0); then the Natural instance away
      --  from index 0, with two query heads to each key/value head.
      declare
         generic
            type Index is range <>;
            type Array_Type is array (Index range <>) of Real;
         procedure Fill_Weights
           (A : out Array_Type; Off, Heads, Seq, Pos : Natural);

         procedure Fill_Weights
           (A : out Array_Type; Off, Heads, Seq, Pos : Natural) is
         begin
            for K in A'Range loop
               A (K) := 1000.0;
            end loop;
            for H in 0 .. Heads - 1 loop
               declare
                  First : constant Index := A'First + Index (H * Seq);
                  Sum   : Real := 0.0;
               begin
                  for T in 0 .. Pos loop
                     declare
                        E : constant Real := Flat (Off + H * Seq + T) * 16.0;
                     begin
                        A (First + Index (T)) := E * E + 1.0 / 64.0;
                        Sum := Sum + A (First + Index (T));
                     end;
                  end loop;
                  for T in 0 .. Pos loop
                     A (First + Index (T)) := A (First + Index (T)) / Sum;
                  end loop;
               end;
            end loop;
         end Fill_Weights;

         procedure Fill_Att is new Fill_Weights (Att_Index, Att_Array);
         procedure Fill_Nat is new Fill_Weights (Natural, Vector);

         --  M (r, c) := Flat (Off + r * columns + c) * Scale, counting r and
         --  c from M's first row and column.
         procedure Fill_Cache
           (M : out Cache_Matrix; Off : Natural; Scale : Real) is
         begin
            for R in M'Range (1) loop
               for J in M'Range (2) loop
                  M (R, J) :=
                    Flat (Off + Natural (R - M'First (1)) * M'Length (2)
                          + Natural (J - M'First (2))) * Scale;
               end loop;
            end loop;
         end Fill_Cache;

         procedure Fill_Matrix (M : out Matrix; Off : Natural; Scale : Real)
         is
         begin
            for R in M'Range (1) loop
               for J in M'Range (2) loop
                  M (R, J) :=
                    Flat (Off + (R - M'First (1)) * M'Length (2)
                          + (J - M'First (2))) * Scale;
               end loop;
            end loop;
         end Fill_Matrix;

         S   : constant Positive := C.Seq_Len;
         NH  : constant Positive := C.N_Heads;
         KC  : constant Engine.Cache_Ref :=
           new Cache_Matrix (Position, KV_Index);
         VC  : constant Engine.Cache_Ref :=
           new Cache_Matrix (Position, KV_Index);
         DKC : constant Engine.Cache_Ref :=
           new Cache_Matrix (Position, KV_Index);
         DVC : constant Engine.Cache_Ref :=
           new Cache_Matrix (Position, KV_Index);
         Q   : constant Engine.Dim_Ref := new Dim_Vector;
         DXb : constant Engine.Dim_Ref := new Dim_Vector;
         DQ  : constant Engine.Dim_Ref := new Dim_Vector;
         A   : constant Engine.Att_Ref := new Att_Vector;
         DA  : constant Engine.Att_Ref := new Att_Vector;
         Row : constant Engine.KV_Ref := new KV_Vector;

         procedure Call (J, P : Natural) is
            Off  : constant Natural := 700_000 + J * 10_000;
            Name : constant String := "atb.p" & Img (P);
            DS   : constant Vector_Access :=
              new Vector (0 .. NH * (P + 1) - 1);
         begin
            Fill_Dim (Q.all, Off, 16.0);
            Fill_Dim (DXb.all, Off + 1000, 64.0);
            Fill_Att (A.all, Off + 2000, NH, S, P);
            Attention_Backward
              (DQ.all, DKC.all, DVC.all, DA.all, DXb.all, A.all, Q.all,
               KC.all, VC.all, P, Shape.Head_Size);
            Put_Dim (Name & ".dq", DQ.all);
            for H in 0 .. NH - 1 loop
               for T in 0 .. P loop
                  DS (H * (P + 1) + T) := DA (Att_Index (H * S + T));
               end loop;
            end loop;
            Put_Natural (Name & ".ds", DS.all);
         end Call;
      begin
         Fill_Cache (KC.all, 300_000, 16.0);
         Fill_Cache (VC.all, 400_000, 16.0);
         Fill_Cache (DKC.all, 500_000, 1.0);
         Fill_Cache (DVC.all, 600_000, 1.0);
         for E of DA.all loop
            E := 0.0;
         end loop;
         Call (0, S - 1);
         Call (1, 7);
         Call (2, 0);
         for R of Natural_List'(0, 7, 8, S - 1) loop
            for J in KV_Index loop
               Row (J) := DKC (Position (R), J);
            end loop;
            Put_KV ("atb.dk.r" & Img (R), Row.all);
            for J in KV_Index loop
               Row (J) := DVC (Position (R), J);
            end loop;
            Put_KV ("atb.dv.r" & Img (R), Row.all);
         end loop;

         declare
            NQ   : constant Vector_Access := new Vector (3 .. 34);
            NG   : constant Vector_Access := new Vector (6 .. 37);
            NDQ  : constant Vector_Access := new Vector (2 .. 33);
            NK   : constant Matrix_Access := new Matrix (2 .. 13, 4 .. 19);
            NV   : constant Matrix_Access := new Matrix (1 .. 12, 3 .. 18);
            NDK  : constant Matrix_Access := new Matrix (4 .. 15, 1 .. 16);
            NDV  : constant Matrix_Access := new Matrix (3 .. 14, 2 .. 17);
            NA   : constant Vector_Access := new Vector (5 .. 52);
            NDA  : constant Vector_Access := new Vector (2 .. 49);
            NRow : constant Vector_Access := new Vector (0 .. 15);
         begin
            Fill_Matrix (NK.all, 800_000, 16.0);
            Fill_Matrix (NV.all, 800_300, 16.0);
            Fill_Matrix (NDK.all, 800_600, 1.0);
            Fill_Matrix (NDV.all, 800_900, 1.0);
            for E of NDA.all loop
               E := 0.0;
            end loop;
            for Call in 0 .. 1 loop
               declare
                  P    : constant Natural := (if Call = 0 then 5 else 0);
                  Off  : constant Natural := 801_200 + Call * 1000;
                  Name : constant String := "atb.nat.p" & Img (P);
                  NDS  : constant Vector_Access :=
                    new Vector (0 .. 4 * (P + 1) - 1);
               begin
                  Fill_Natural (NQ.all, Off, 16.0);
                  Fill_Natural (NG.all, Off + 100, 64.0);
                  Fill_Nat (NA.all, Off + 200, 4, 12, P);
                  Attention_Backward
                    (NDQ.all, NDK.all, NDV.all, NDA.all, NG.all, NA.all,
                     NQ.all, NK.all, NV.all, P, 8);
                  Put_Natural (Name & ".dq", NDQ.all);
                  for H in 0 .. 3 loop
                     for T in 0 .. P loop
                        NDS (H * (P + 1) + T) := NDA (2 + H * 12 + T);
                     end loop;
                  end loop;
                  Put_Natural (Name & ".ds", NDS.all);
               end;
            end loop;
            for R of Natural_List'(0, 5, 6, 11) loop
               for J in 0 .. 15 loop
                  NRow (J) := NDK (4 + R, 1 + J);
               end loop;
               Put_Natural ("atb.nat.dk.r" & Img (R), NRow.all);
               for J in 0 .. 15 loop
                  NRow (J) := NDV (3 + R, 2 + J);
               end loop;
               Put_Natural ("atb.nat.dv.r" & Img (R), NRow.all);
            end loop;
         end;
      end;
   end Dump_Backward;

   procedure Dump_Generate (Path : String; C : Config) is
      package Shape is new Llamada.Shapes (C);
      package Engine is new Llamada.Engine (Shape);
      package Gen is new Llamada.Generation (Engine);
      use Llamada.Sampling;
      use Llamada.Sampling.Untyped;

      W         : Engine.Weights;
      St        : Engine.Run_State;
      Positions : Natural;

      --  The ids-as-text stand-in tokenizer in ref_dump.c makes run.c's
      --  real generate () print each next token on its own line.
      procedure Put_Next (Prev, Next : Natural) is
         pragma Unreferenced (Prev);
      begin
         Put_Line (Img (Next));
      end Put_Next;

      procedure Put_Pair (Prev, Next : Natural) is
      begin
         Put_Line (Img (Prev) & " " & Img (Next));
      end Put_Pair;

      function Image (Prompt : Token_Array) return String is
        (if Prompt'Length = 1 then Img (Prompt (Prompt'First))
         else Img (Prompt (Prompt'First)) & ","
              & Image (Prompt (Prompt'First + 1 .. Prompt'Last)));

      --  Temperature 0: sample () is sample_argmax; top-p and seed unused.
      Greedy  : Sampler;
      Sampled : Sampler;

      --  Prompts given as ids, against the loop lifted from generate ().
      procedure Run
        (Name   : String;
         Prompt : Token_Array;
         Steps  : Positive;
         With_S : in out Sampler)
      is
      begin
         Put_Line
           ("case " & Name & " steps " & Img (Steps)
            & " prompt " & Image (Prompt));
         Gen.Generate
           (W, St, With_S, Prompt, Steps, Put_Pair'Access, Positions);
         Put_Line ("end pos " & Img (Positions));
      end Run;

      Once_Upon_A_Time : constant Token_Array := (BOS, 9038, 2501, 263, 931);
   begin
      --  Through the typed engine and its own loader, as llamada runs.
      Engine.Load (Path, W);
      Engine.Allocate (St);
      Build (Greedy, C.Vocab_Size, 0.0, 0.9, 1);

      --  An empty prompt (just BOS), against run.c's own generate (),
      --  which ends with a newline.
      for Steps of Natural_List'(C.Seq_Len, 1) loop
         Put_Line ("case bos steps " & Img (Steps));
         Gen.Generate
           (W, St, Greedy, (1 => BOS), Steps, Put_Next'Access, Positions);
         New_Line;
      end loop;

      Run ("once_upon_a_time", Once_Upon_A_Time, 64, Greedy);
      --  Greedy from BOS writes " Once upon a time" by itself, so the case
      --  above cannot tell forcing from sampling.  Reversed, the prompt is
      --  nothing the model would choose.
      Run ("reversed_prompt", (BOS, 931, 263, 2501, 9038), 16, Greedy);
      Run ("prompt_longer_than_steps", Once_Upon_A_Time, 3, Greedy);
      Run ("bos_inside_prompt", (BOS, 9038, BOS, 2501), 10, Greedy);

      --  Sampled: from an empty prompt with top-p, and (top-p 1) with
      --  sample_mult, against run.c's own generate (); then a prompt,
      --  where no coin may be drawn while the prompt is forced.
      Build (Sampled, C.Vocab_Size, 1.0, 0.9, 42);
      Put_Line ("case bos_sampled temperature 1 topp 0.9 seed 42 steps "
                & Img (C.Seq_Len));
      Gen.Generate
        (W, St, Sampled, (1 => BOS), C.Seq_Len, Put_Next'Access, Positions);
      New_Line;
      Build (Sampled, C.Vocab_Size, 1.0, 1.0, 7);
      Put_Line ("case bos_sampled temperature 1 topp 1 seed 7 steps 64");
      Gen.Generate
        (W, St, Sampled, (1 => BOS), 64, Put_Next'Access, Positions);
      New_Line;
      Build (Sampled, C.Vocab_Size, 1.0, 0.9, 42);
      Run ("once_upon_a_time_sampled", Once_Upon_A_Time, 40, Sampled);

      --  Ties, which real logits almost never produce: the first of
      --  equal maxima must win.
      Put_Line
        ("argmax ties "
         & Img (Argmax (Vector'(0.0, 3.0, 1.0, 3.0, 2.0, 3.0))) & " "
         & Img (Argmax (Vector'(2.0, 2.0, 2.0))) & " "
         & Img (Argmax (Vector'(-1.0, -2.0, -1.0))) & " "
         & Img (Argmax (Vector'(1 => 5.0))));
   end Dump_Generate;

   procedure Dump_Sample (CP : Llamada.Model.Checkpoint) is
      use Llamada.Sampling;
      use Llamada.Sampling.Untyped;

      N      : constant Positive := CP.Cfg.Vocab_Size;
      Logits : constant Vector_Access := new Vector (0 .. N - 1);

      --  The coins every distribution is sampled with: 16 from the
      --  generator seeded 2024, then exact edges (0, quarters, the float
      --  just below 1), where a coin can equal a running sum.
      Coins : Vector (0 .. 20);

      --  FNV-1a over a probindex buffer's 32-bit words, prob then index.
      function Fnv_Buffer (B : Prob_Index_Array) return Unsigned_64 is
         H : Unsigned_64 := 16#CBF2_9CE4_8422_2325#;
      begin
         for E of B loop
            H := (H xor Unsigned_64 (Bits (E.Prob)))
                 * 16#0000_0100_0000_01B3#;
            H := (H xor Unsigned_64 (Unsigned_32'Mod (E.Index)))
                 * 16#0000_0100_0000_01B3#;
         end loop;
         return H;
      end Fnv_Buffer;

      --  Sample_Mult with every coin, then for each top-p: Sample_Top_P
      --  with every coin on a zero-filled buffer, with the buffer's hash
      --  after the first call (candidates and their sorted order, ties
      --  included).
      procedure Put_Draws (Label : String; Probs : Vector; Topps : Vector)
      is
         Buffer : constant Prob_Index_Access :=
           new Prob_Index_Array (0 .. Probs'Length - 1);
      begin
         Put (Label & " fnv " & Hex (Fnv (Probs)) & " mult:");
         for Coin of Coins loop
            Put (" " & Img (Sample_Mult (Probs, Coin)));
         end loop;
         New_Line;
         for P of Topps loop
            for E of Buffer.all loop
               E := (Prob => 0.0, Index => 0);
            end loop;
            Put (Label & " topp " & Hex (Bits (P)) & ":");
            for K in Coins'Range loop
               Put (" " & Img (Sample_Top_P (Probs, P, Buffer.all,
                                             Coins (K))));
               if K = Coins'First then
                  Put (" [" & Hex (Fnv_Buffer (Buffer.all)) & "]");
               end if;
            end loop;
            New_Line;
         end loop;
      end Put_Draws;

      --  Column K of the token embedding table, times Scale: a
      --  vocabulary-sized vector straight from the weights.
      procedure Column (K : Natural; Scale : Real) is
      begin
         for I in 0 .. N - 1 loop
            Logits (I) := CP.W.Token_Embedding (I, K) * Scale;
         end loop;
      end Column;

      Seeds  : constant array (1 .. 5) of Random_State :=
        (1, 42, 16#FFFF_FFFF_FFFF_FFFB#,  --  -s -5
         16#FFFF_FFFF_FFFF_FFFF#, 16#1234_5678_9ABC_DEF0#);
      Cols   : constant array (1 .. 3) of Natural := (0, 5, 100);
      Scales : constant array (1 .. 3) of Natural := (1, 30, 200);

      type Setting is record
         Temperature : Real;
         Top_P       : Real;
         Seed        : Random_State;
      end record;
      Settings : constant array (1 .. 8) of Setting :=
        ((0.0, 0.9, 1), (1.0, 0.9, 42), (1.0, 1.0, 42), (1.0, 0.0, 42),
         (0.5, 0.5, 7), (2.0, 0.95, 16#FFFF_FFFF_FFFF_FFFB#),
         (0.01, 0.9, 3), (1.0E30, 0.9, 11));
   begin
      declare
         State : Random_State := 2024;
      begin
         for I in 0 .. 15 loop
            Coins (I) := Random_F32 (State);
         end loop;
      end;
      Coins (16 .. 20) := (0.0, 0.25, 0.5, 0.75, Real'Pred (1.0));

      --  The generator: 8 Random_U32, then 8 Random_F32 (as bits).
      for Seed of Seeds loop
         declare
            State : Random_State := Seed;
         begin
            Put ("rng " & Hex (Unsigned_64 (Seed)) & " u32:");
            for I in 1 .. 8 loop
               Put (" " & Hex (Random_U32 (State)));
            end loop;
            Put (" f32:");
            for I in 1 .. 8 loop
               Put (" " & Hex (Bits (Random_F32 (State))));
            end loop;
            New_Line;
         end;
      end loop;

      --  Distributions from the weights: a scaled embedding column through
      --  Softmax, then every coin through Sample_Mult and Sample_Top_P.
      for C in Cols'Range loop
         Column (Cols (C), Real (Scales (C)));
         Llamada.Kernels.Softmax (Logits.all);
         Put_Draws ("dist " & Img (Cols (C)) & " " & Img (Scales (C)),
                    Logits.all, (0.1, 0.5, 0.9, 0.99));
      end loop;

      --  Sample itself, 6 calls per sampler, each on fresh logits, with
      --  the hash of what Sample leaves in them.  Temperature 1e30
      --  flattens the distribution to equal probabilities, so the top-p
      --  choice rests on qsort's order of ties alone.
      for G of Settings loop
         for C in 1 .. 2 loop
            declare
               Smp : Sampler;
            begin
               Build (Smp, N, G.Temperature, G.Top_P, G.Seed);
               Put ("sample t " & Hex (Bits (G.Temperature))
                    & " p " & Hex (Bits (G.Top_P))
                    & " seed " & Hex (Unsigned_64 (G.Seed))
                    & " col " & Img (Cols (C)) & ":");
               for Call in 1 .. 6 loop
                  Column (Cols (C), Real (Scales (C)));
                  declare
                     Next : constant Natural := Sample (Smp, Logits.all);
                  begin
                     Put (" " & Img (Next) & "/" & Hex (Fnv (Logits.all)));
                  end;
               end loop;
               New_Line;
            end;
         end loop;
      end loop;

      --  Hand-built: ties of every size from a few to a few dozen (in case
      --  the C library sorts short runs differently), and exact
      --  boundaries in powers of two: a probability equal to the cutoff,
      --  a running sum equal to top-p, coins equal to running sums, sums
      --  short of 1.
      for M of Natural_List'(4, 7, 12, 30, 50) loop
         declare
            Hand : Vector (0 .. M - 1) := (others => 1.0 / Real (M));
            X    : constant Real := 1.0 / Real (M + (M + 2) / 3);
         begin
            Put_Draws ("ties " & Img (M) & " equal", Hand, (0.5, 0.9));
            for I in Hand'Range loop
               Hand (I) := (if I mod 3 = 0 then 2.0 * X else X);
            end loop;
            Put_Draws ("ties " & Img (M) & " mixed", Hand, (0.5, 0.9));
         end;
      end loop;
      Put_Draws ("cutoff_equal", (0.125, 0.5, 0.25, 0.0625, 0.0625),
                 (0 => 0.5));
      Put_Draws ("sum_equal_topp", (0.5, 0.25, 0.125, 0.125), (0 => 0.75));
      Put_Draws ("coin_equal_cdf", (0.25, 0.25, 0.5), (0 => 0.9));
      Put_Draws ("coin_equal_cdf_topp", (0.5, 0.25, 0.25), (0 => 0.9));
      Put_Draws ("sum_short_of_1", (0.3, 0.3, 0.3), (0 => 0.95));

      --  Sample at temperature 2 ** (-127), where the negative logits
      --  divided by it overflow to -infinity in C but the largest
      --  (2 ** 127) does not: softmax turns those into exactly 0.
      declare
         Tiny : Sampler;
         L    : Vector (0 .. 3);
      begin
         Build (Tiny, 4, From_Bits (16#0040_0000#), 0.9, 5);
         Put ("sample_negative_overflow:");
         for Call in 1 .. 3 loop
            L := (1.0, -3.0, 0.5, -2.0);
            declare
               Next : constant Natural := Sample (Tiny, L);
            begin
               Put (" " & Img (Next) & "/" & Hex (Fnv (L)));
            end;
         end loop;
         New_Line;
      end;
   end Dump_Sample;

   procedure Dump_Decode
     (CP : Llamada.Model.Checkpoint; Tokenizer_Path : String)
   is
      use Llamada.Tokenizer;

      T : Llamada.Tokenizer.Tokenizer;

      function Field (Piece : String) return String is
        (" " & Hex_Bytes (Piece)
         & (if Printable (Piece)'Length > 0 then " 1" else " 0"));
   begin
      Load (T, Tokenizer_Path, CP.Cfg.Vocab_Size);
      for Id in 0 .. CP.Cfg.Vocab_Size - 1 loop
         Put_Line
           (Img (Id)
            & Field (Decode (T, 0, Id))
            & Field (Decode (T, BOS, Id)));
      end loop;
   end Dump_Decode;

   --  The test texts below are written with C's escapes, so that they read
   --  the same as ref_dump.c's: \t, \n, \r and \xHH (exactly two hex
   --  digits; the C list splits a literal where a hex digit follows).
   function Unescape (S : String) return String is
      function Digit (C : Character) return Natural is
        (case C is
            when '0' .. '9' => Character'Pos (C) - Character'Pos ('0'),
            when 'A' .. 'F' => Character'Pos (C) - Character'Pos ('A') + 10,
            when others     => raise Program_Error with "bad hex digit");

      Result : String (1 .. S'Length);
      N      : Natural := 0;
      K      : Positive := S'First;
   begin
      while K <= S'Last loop
         N := N + 1;
         if S (K) = '\' then
            case S (K + 1) is
               when 't' => Result (N) := ASCII.HT;
               when 'n' => Result (N) := ASCII.LF;
               when 'r' => Result (N) := ASCII.CR;
               when 'x' =>
                  Result (N) := Character'Val
                    (16 * Digit (S (K + 2)) + Digit (S (K + 3)));
                  K := K + 2;
               when others => raise Program_Error with "bad escape";
            end case;
            K := K + 2;
         else
            Result (N) := S (K);
            K := K + 1;
         end if;
      end loop;
      return Result (1 .. N);
   end Unescape;

   procedure Dump_Encode
     (CP : Llamada.Model.Checkpoint; Tokenizer_Path : String)
   is
      use Llamada.Tokenizer;

      T : Llamada.Tokenizer.Tokenizer;

      Window_Starts : constant array (1 .. 6) of Natural :=
        (250, 1000, 5000, 10000, 20000, 31980);

      --  "<label> <bos><eos>: <ids>"
      procedure Put_Encoding
        (From     : Llamada.Tokenizer.Tokenizer;
         Label    : String;
         Text     : String;
         With_BOS : Boolean;
         With_EOS : Boolean)
      is
         Tokens : Token_Array (1 .. Text'Length + 3);
         Count  : Natural;
      begin
         Encode (From, Text, With_BOS, With_EOS, Tokens, Count);
         Put (Label & " " & (if With_BOS then "1" else "0")
              & (if With_EOS then "1" else "0") & ":");
         for Id of Tokens (1 .. Count) loop
            Put (" " & Img (Id));
         end loop;
         New_Line;
      end Put_Encoding;

      --  With BOS and no EOS, as run.c's generate () encodes a prompt;
      --  with All_Flags, then also the other three combinations.
      procedure Put_Text (Text : String; All_Flags : Boolean := False) is
         Label : constant String := "text " & Hex_Bytes (Text);
      begin
         Put_Encoding (T, Label, Text, True, False);
         if All_Flags then
            Put_Encoding (T, Label, Text, False, False);
            Put_Encoding (T, Label, Text, True, True);
            Put_Encoding (T, Label, Text, False, True);
         end if;
      end Put_Text;
   begin
      Load (T, Tokenizer_Path, CP.Cfg.Vocab_Size);

      --  Hand-picked texts: runs of letters and spaces (equal scores, so
      --  the leftmost merge must win), whitespace and punctuation (byte
      --  fallback), the special tokens' text, valid UTF-8 of every length,
      --  Latin-1 (what run.c receives for "café" on Windows), and broken
      --  UTF-8: stray continuation bytes, too many of them, cut-off
      --  characters.
      Put_Text ("", All_Flags => True);
      Put_Text ("Once upon a time", All_Flags => True);
      Put_Text ("aaa");
      Put_Text ("aaaa");
      Put_Text ("aaaaaaa");
      Put_Text ("  ");
      Put_Text ("   ");
      Put_Text ("    ");
      Put_Text ("        ");
      Put_Text (" a  b   c    d ");
      Put_Text (Unescape ("a\tb"));
      Put_Text (Unescape ("a\nb\n"));
      Put_Text (Unescape ("\r\n"));
      Put_Text ("hello world");
      Put_Text ("Hello, World! 123 4567 89.0");
      Put_Text ("The quick brown fox jumps over the lazy dog.");
      Put_Text ("don't stop");
      Put_Text ("1+1=2");
      Put_Text ("<s>");
      Put_Text ("</s>");
      Put_Text ("<unk>");
      Put_Text ("<0x41>");
      Put_Text (Unescape ("\n<s>\n"));
      Put_Text ("Lily and Ben were friends. They liked to play in the park.");
      Put_Text (Unescape ("caf\xC3\xA9"));
      Put_Text (Unescape ("na\xC3\xAFve"));
      Put_Text (Unescape ("\xE2\x82\xAC100"));
      Put_Text (Unescape ("\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E"));
      Put_Text (Unescape ("\xF0\x9F\x98\x80"));
      Put_Text (Unescape ("a\xF0\x9F\x98\x80b"));
      Put_Text (Unescape ("\xC3\xA9\xC3\xA9"));
      Put_Text (Unescape ("caf\xE9"));
      Put_Text (Unescape ("\xE9t\xE9"));
      Put_Text (Unescape ("\x80"));
      Put_Text (Unescape ("\x80\x80\x80\x80\x80\x80"));
      Put_Text (Unescape ("\xC3"));
      Put_Text (Unescape ("\xC3 x"));
      Put_Text (Unescape ("\xF8\x88\x80\x80\x80"));
      Put_Text (Unescape ("\xFF\xFE"));
      Put_Text (Unescape ("a\xE2\x82"));
      Put_Text (Unescape ("\xF0\x9F\x98\x80\x80"));

      --  Long texts, for many rounds of merging: one sentence repeated,
      --  and runs of 20 consecutive vocabulary pieces glued together.
      declare
         Sentence : constant String := "Once upon a time, ";
         Repeated : String (1 .. 16 * Sentence'Length);
      begin
         for I in 0 .. 15 loop
            Repeated (I * Sentence'Length + 1 .. (I + 1) * Sentence'Length)
              := Sentence;
         end loop;
         Put_Encoding (T, "repeat 16", Repeated, True, False);
      end;
      for Start of Window_Starts loop
         if Start + 20 <= Vocab_Size (T) then
            declare
               Glued : Ada.Strings.Unbounded.Unbounded_String;
            begin
               for Id in Start .. Start + 19 loop
                  Ada.Strings.Unbounded.Append (Glued, Piece (T, Id));
               end loop;
               Put_Encoding
                 (T, "window " & Img (Start),
                  Ada.Strings.Unbounded.To_String (Glued), True, False);
            end;
         end if;
      end loop;

      --  A hand-built vocabulary for what tokenizer.bin never does: BOS
      --  merging with the next token ("<s> "), a pair scoring exactly
      --  run.c's starting best of -1e10 ("ab", never merged), a merge
      --  with EOS ("b</s>", never made: EOS comes after merging) and an
      --  outright tie ("aa" twice in "aaa").
      declare
         use Llamada.Tokenizer.Hand_Built;

         H      : Llamada.Tokenizer.Tokenizer;
         Pieces : constant Text_Array :=
           (new String'("<unk>"), new String'("<s>"), new String'("</s>"),
            new String'(" "), new String'("a"), new String'("b"),
            new String'("<s> "), new String'("aa"), new String'("ab"),
            new String'("b</s>"), new String'(" b"), new String'("ba"));
         Scores : constant Vector :=
           (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 1.0, -1.0E10, 5.0, 0.5, 2.0);

         procedure Put_Hand (Text : String) is
            Label : constant String := "hand " & Hex_Bytes (Text);
         begin
            Put_Encoding (H, Label, Text, True, False);
            Put_Encoding (H, Label, Text, False, False);
            Put_Encoding (H, Label, Text, True, True);
            Put_Encoding (H, Label, Text, False, True);
         end Put_Hand;
      begin
         Build (H, Pieces, Scores);
         Put_Hand ("");
         Put_Hand ("a");
         Put_Hand ("b");
         Put_Hand ("aa");
         Put_Hand ("aaa");
         Put_Hand ("ab");
         Put_Hand ("ba");
         Put_Hand ("bab");
         Put_Hand ("abba");
         Put_Hand ("aaab");
      end;

      --  Every piece of the vocabulary, as text.
      for Id in 0 .. Vocab_Size (T) - 1 loop
         Put_Encoding (T, "piece " & Img (Id), Piece (T, Id), True, False);
      end loop;
   end Dump_Encode;

end Llamada.Diagnostics;
