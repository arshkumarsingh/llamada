with Ada.Unchecked_Conversion;

package body Llamada.Model is

   use Ada.Streams;
   use Ada.Streams.Stream_IO;

   pragma Compile_Time_Error
     (Real'Size /= 32, "checkpoint tensors are 32-bit floats");
   pragma Compile_Time_Error
     (Stream_Element'Size /= 8, "expected 8-bit stream elements");

   Real_Bytes   : constant := 4;
   Header_Bytes : constant := 7 * 4;
   --  A saved checkpoint's magic, version, iteration count and
   --  best_val_loss.
   Prefix_Bytes : constant := 12 + 3 * 4;

   pragma Compile_Time_Error
     (Saved_Magic'Length /= 12, "the saved checkpoint's magic is 12 bytes");

   type Raw_Header is array (1 .. 7) of Interfaces.Integer_32;
   --  The version, the iterations, best_val_loss's bits.
   type Raw_Prefix is array (1 .. 3) of Interfaces.Integer_32;

   function To_Real is new Ada.Unchecked_Conversion
     (Interfaces.Integer_32, Real);
   function To_Bits is new Ada.Unchecked_Conversion
     (Real, Interfaces.Integer_32);

   function Parameter_Count (C : Config) return Long_Long_Integer is
      D  : constant Long_Long_Integer := Long_Long_Integer (C.Dim);
      H  : constant Long_Long_Integer := Long_Long_Integer (C.Hidden_Dim);
      KV : constant Long_Long_Integer := Long_Long_Integer (KV_Dim (C));
      V  : constant Long_Long_Integer := Long_Long_Integer (C.Vocab_Size);
      Per_Layer : constant Long_Long_Integer :=
        2 * D             --  RMS_Att, RMS_FFN
        + 2 * D * D       --  Wq, Wo
        + 2 * KV * D      --  Wk, Wv
        + 3 * H * D;      --  W1, W2, W3
   begin
      return V * D                                  --  token embedding
        + Long_Long_Integer (C.N_Layers) * Per_Layer
        + D                                         --  final rmsnorm
        + (if C.Shared_Classifier then 0 else V * D);
   end Parameter_Count;

   --  Floats occupied by the precomputed RoPE tables (freq_cis_real and
   --  freq_cis_imag) that run.c skips.  Same integer arithmetic as run.c:
   --  two skips of seq_len * head_size / 2.
   function Rope_Skip (C : Config) return Long_Long_Integer is
     (2 * (Long_Long_Integer (C.Seq_Len)
           * Long_Long_Integer (Head_Size (C)) / 2));

   function Rope_Floats (C : Config) return Long_Long_Integer is
     (Rope_Skip (C));

   function Expected_Bytes (C : Config) return Long_Long_Integer is
     (Header_Bytes + Real_Bytes * (Parameter_Count (C) + Rope_Skip (C)));

   --  A saved checkpoint's: the prefix, the model, its two moments.
   function Expected_Saved_Bytes (C : Config) return Long_Long_Integer is
     (Prefix_Bytes + Expected_Bytes (C)
      + 2 * Real_Bytes * Parameter_Count (C));

   --  Fill N bytes at Target straight from the file with one Read.
   --  Element-by-element 'Read would make one call per float (15M of them
   --  for stories15M); overlaying a byte array makes it one fread.
   procedure Read_Into
     (F : File_Type; Target : System.Address; N : Stream_Element_Offset)
   is
      Buffer : Stream_Element_Array (1 .. N)
        with Import, Address => Target;
      Last   : Stream_Element_Offset;
   begin
      Read (F, Buffer, Last);
      if Last /= Buffer'Last then
         raise Format_Error with "checkpoint is truncated";
      end if;
   end Read_Into;

   procedure Read_Floats
     (R : in out Reader; Target : System.Address; Count : Positive) is
   begin
      Read_Into (R.F, Target, Stream_Element_Offset (Count) * Real_Bytes);
   end Read_Floats;

   --  Read_Into's inverse: N bytes at Source into F with one Write.
   procedure Write_From
     (F : File_Type; Source : System.Address; N : Stream_Element_Offset)
   is
      Buffer : constant Stream_Element_Array (1 .. N)
        with Import, Address => Source;
   begin
      Write (F, Buffer);
   end Write_From;

   procedure Write_Floats
     (F      : File_Type;
      Source : System.Address;
      Count  : Positive) is
   begin
      Write_From (F, Source, Stream_Element_Offset (Count) * Real_Bytes);
   end Write_Floats;

   procedure Write_Header (F : File_Type; Cfg : Config) is
      use type Interfaces.Integer_32;
      Vocab : constant Interfaces.Integer_32 :=
        Interfaces.Integer_32 (Cfg.Vocab_Size);
      Raw   : constant Raw_Header :=
        (Interfaces.Integer_32 (Cfg.Dim),
         Interfaces.Integer_32 (Cfg.Hidden_Dim),
         Interfaces.Integer_32 (Cfg.N_Layers),
         Interfaces.Integer_32 (Cfg.N_Heads),
         Interfaces.Integer_32 (Cfg.N_KV_Heads),
         (if Cfg.Shared_Classifier then Vocab else -Vocab),
         Interfaces.Integer_32 (Cfg.Seq_Len));
   begin
      Write_From (F, Raw'Address, Header_Bytes);
   end Write_Header;

   function Decode (Raw : Raw_Header) return Config is
      use type Interfaces.Integer_32;

      function Field (I : Positive; Name : String) return Positive is
      begin
         if Raw (I) <= 0 then
            raise Format_Error with
              "header field " & Name & " is"
              & Interfaces.Integer_32'Image (Raw (I));
         end if;
         return Positive (Raw (I));
      end Field;

      Vocab : constant Interfaces.Integer_32 := Raw (6);
   begin
      if Vocab = 0 or else Vocab = Interfaces.Integer_32'First then
         raise Format_Error with "header field vocab_size is invalid";
      end if;

      return C : constant Config :=
        (Dim               => Field (1, "dim"),
         Hidden_Dim        => Field (2, "hidden_dim"),
         N_Layers          => Field (3, "n_layers"),
         N_Heads           => Field (4, "n_heads"),
         N_KV_Heads        => Field (5, "n_kv_heads"),
         Vocab_Size        => Positive (abs Vocab),
         Seq_Len           => Field (7, "seq_len"),
         Shared_Classifier => Vocab > 0)
      do
         if C.Dim mod C.N_Heads /= 0 then
            raise Format_Error with "dim is not a multiple of n_heads";
         elsif C.N_Heads mod C.N_KV_Heads /= 0 then
            raise Format_Error with "n_heads is not a multiple of n_kv_heads";
         elsif Head_Size (C) mod 2 /= 0 then
            raise Format_Error with "RoPE needs an even head size";
         elsif not Valid (C) then
            raise Format_Error with
              "a dimension (or n_heads * seq_len) is longer than"
              & Integer'Image (Max_Length);
         end if;
      end return;
   end Decode;

   procedure Open (R : in out Reader; Path : String; Cfg : out Config) is
      Raw : Raw_Header;
   begin
      Open (R.F, In_File, Path);
      Read_Into (R.F, Raw'Address, Header_Bytes);
      Cfg := Decode (Raw);

      --  Check the size before allocating anything, so a file that is not
      --  a checkpoint fails here instead of in a huge allocation.
      if Expected_Bytes (Cfg) /= Long_Long_Integer (Size (R.F)) then
         raise Format_Error with
           "header implies" & Long_Long_Integer'Image (Expected_Bytes (Cfg))
           & " bytes but the file has" & Count'Image (Size (R.F));
      end if;
   end Open;

   procedure Close (R : in out Reader) is
   begin
      --  The reader must have consumed every byte.
      if Index (R.F) /= Size (R.F) + 1 then
         raise Format_Error with
           "loader stopped at byte" & Count'Image (Index (R.F) - 1)
           & " of" & Count'Image (Size (R.F));
      end if;
      Close (R.F);
   end Close;

   procedure Abandon (R : in out Reader) is
   begin
      if Is_Open (R.F) then
         Close (R.F);
      end if;
   end Abandon;

   procedure Read_Tensors (R : in out Reader; Cfg : Config) is
   begin
      Embedding (R);
      for T of File_Order loop
         for Layer in 0 .. Cfg.N_Layers - 1 loop
            if T in Norm_Tensor then
               Layer_Norm (R, T, Layer);
            else
               Layer_Weight (R, T, Layer);
            end if;
         end loop;
      end loop;
      Final_Norm (R);

      --  run.c computes RoPE on the fly and steps over the stored tables;
      --  they are kept only for a checkpoint written from these weights.
      if not R.Keep then
         Set_Index (R.F, Index (R.F) + Count (Rope_Skip (Cfg) * Real_Bytes));
      elsif Rope_Skip (Cfg) > Max_Length then
         raise Format_Error with
           "RoPE tables of more than" & Integer'Image (Max_Length)
           & " floats: too many to keep for a checkpoint written from them";
      else
         R.Rope := new Vector (0 .. Natural (Rope_Skip (Cfg)) - 1);
         Read_Floats (R, R.Rope.all'Address, R.Rope'Length);
      end if;

      if not Cfg.Shared_Classifier then
         Classifier (R);
      end if;
   end Read_Tensors;

   procedure Keep_Rope (R : in out Reader) is
   begin
      R.Keep := True;
   end Keep_Rope;

   function Rope (R : Reader) return Vector_Access is (R.Rope);

   function Read_Config (Path : String) return Config is
      R   : Reader;
      Cfg : Config;
   begin
      Open (R, Path, Cfg);
      Abandon (R);
      return Cfg;
   exception
      when others =>
         Abandon (R);
         raise;
   end Read_Config;

   procedure Open_Saved
     (R          : in out Reader;
      Path       : String;
      Cfg        : out Config;
      Iterations : out Natural;
      Best       : out Real)
   is
      use type Interfaces.Integer_32;
      Magic  : String (Saved_Magic'Range);
      Prefix : Raw_Prefix;
      Raw    : Raw_Header;
   begin
      Open (R.F, In_File, Path);
      if Size (R.F) < Prefix_Bytes + Header_Bytes then
         raise Format_Error with
           Path & ": not a checkpoint llamada_train saved (too short)";
      end if;
      Read_Into (R.F, Magic'Address, Magic'Length);
      if Magic /= Saved_Magic then
         raise Format_Error with
           Path & ": not a checkpoint llamada_train saved (no """
           & Saved_Magic & """ at its start)";
      end if;
      Read_Into (R.F, Prefix'Address, Prefix'Length * 4);
      if Prefix (1) /= Saved_Version then
         raise Format_Error with
           Path & ": a saved checkpoint of version"
           & Interfaces.Integer_32'Image (Prefix (1)) & ", not"
           & Integer'Image (Saved_Version);
      elsif Prefix (2) < 0 then
         raise Format_Error with
           Path & ": a saved checkpoint of"
           & Interfaces.Integer_32'Image (Prefix (2)) & " iterations";
      elsif Prefix (3) not in 0 .. 16#7F7F_FFFF# then
         --  By its bits, from +0.0 to the largest float: a NaN or an
         --  infinity would not get as far as a comparison in a development
         --  build.
         raise Format_Error with
           Path & ": a best_val_loss below 0, or not a finite number: not"
           & " a checkpoint llamada_train saved";
      end if;
      Iterations := Natural (Prefix (2));
      Best := To_Real (Prefix (3));
      Keep_Rope (R);
      Read_Into (R.F, Raw'Address, Header_Bytes);
      Cfg := Decode (Raw);
      if Expected_Saved_Bytes (Cfg) /= Long_Long_Integer (Size (R.F)) then
         raise Format_Error with
           Path & ": its header implies"
           & Long_Long_Integer'Image (Expected_Saved_Bytes (Cfg))
           & " bytes but the file has" & Count'Image (Size (R.F));
      end if;
   end Open_Saved;

   function Read_Saved_Config (Path : String) return Config is
      R          : Reader;
      Cfg        : Config;
      Iterations : Natural;
      Best       : Real;
   begin
      Open_Saved (R, Path, Cfg, Iterations, Best);
      Abandon (R);
      return Cfg;
   exception
      when others =>
         Abandon (R);
         raise;
   end Read_Saved_Config;

   procedure Write_Saved_Prefix
     (F          : File_Type;
      Iterations : Natural;
      Best       : Real)
   is
      Magic  : constant String := Saved_Magic;
      Prefix : constant Raw_Prefix :=
        (Saved_Version, Interfaces.Integer_32 (Iterations), To_Bits (Best));
   begin
      Write_From (F, Magic'Address, Magic'Length);
      Write_From (F, Prefix'Address, Prefix'Length * 4);
   end Write_Saved_Prefix;

   --  The untyped checkpoint: every tensor allocated without an initial
   --  value (so nothing is built on the stack; a 37 MB aggregate there
   --  raises Storage_Error), then read into.
   procedure Load (Path : String; Result : out Checkpoint) is
      R : Reader;

      function Read_Vector
        (R : in out Reader; Length : Positive) return Vector_Access
      is
         V : constant Vector_Access := new Vector (0 .. Length - 1);
      begin
         Read_Floats (R, V.all'Address, Length);
         return V;
      end Read_Vector;

      function Read_Matrix
        (R : in out Reader; Rows, Cols : Positive) return Matrix_Access
      is
         M : constant Matrix_Access :=
           new Matrix (0 .. Rows - 1, 0 .. Cols - 1);
      begin
         Read_Floats (R, M.all'Address, Rows * Cols);
         return M;
      end Read_Matrix;

      procedure Embedding (R : in out Reader) is
      begin
         Result.W.Token_Embedding :=
           Read_Matrix (R, Result.Cfg.Vocab_Size, Result.Cfg.Dim);
      end Embedding;

      procedure Layer_Norm
        (R : in out Reader; T : Norm_Tensor; Layer : Natural)
      is
         V : constant Vector_Access := Read_Vector (R, Result.Cfg.Dim);
      begin
         case T is
            when RMS_Att => Result.W.Layers (Layer).RMS_Att := V;
            when RMS_FFN => Result.W.Layers (Layer).RMS_FFN := V;
         end case;
      end Layer_Norm;

      procedure Layer_Weight
        (R : in out Reader; T : Matrix_Tensor; Layer : Natural)
      is
         M  : constant Matrix_Access :=
           Read_Matrix (R, Rows (Result.Cfg, T), Cols (Result.Cfg, T));
         LW : Layer_Weights renames Result.W.Layers (Layer);
      begin
         case T is
            when Wq => LW.Wq := M;
            when Wk => LW.Wk := M;
            when Wv => LW.Wv := M;
            when Wo => LW.Wo := M;
            when W1 => LW.W1 := M;
            when W2 => LW.W2 := M;
            when W3 => LW.W3 := M;
         end case;
      end Layer_Weight;

      procedure Final_Norm (R : in out Reader) is
      begin
         Result.W.RMS_Final := Read_Vector (R, Result.Cfg.Dim);
      end Final_Norm;

      procedure Classifier (R : in out Reader) is
      begin
         Result.W.Classifier :=
           Read_Matrix (R, Result.Cfg.Vocab_Size, Result.Cfg.Dim);
      end Classifier;

      procedure Read_All is new Read_Tensors
        (Embedding, Layer_Norm, Layer_Weight, Final_Norm, Classifier);
   begin
      Open (R, Path, Result.Cfg);
      Result.W.Layers := new Layer_Array (0 .. Result.Cfg.N_Layers - 1);
      Read_All (R, Result.Cfg);
      if Result.Cfg.Shared_Classifier then
         Result.W.Classifier := Result.W.Token_Embedding;
      end if;
      Close (R);
   exception
      when others =>
         Abandon (R);
         raise;
   end Load;

end Llamada.Model;
