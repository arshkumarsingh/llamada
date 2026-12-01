with Ada.Streams.Stream_IO;
with System;

package body Llamada.Model is

   use Ada.Streams;
   use Ada.Streams.Stream_IO;

   pragma Compile_Time_Error
     (Real'Size /= 32, "checkpoint tensors are 32-bit floats");
   pragma Compile_Time_Error
     (Stream_Element'Size /= 8, "expected 8-bit stream elements");

   Real_Bytes   : constant := 4;
   Header_Bytes : constant := 7 * 4;

   type Raw_Header is array (1 .. 7) of Interfaces.Integer_32;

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

   function Expected_Bytes (C : Config) return Long_Long_Integer is
     (Header_Bytes + Real_Bytes * (Parameter_Count (C) + Rope_Skip (C)));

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

   --  Allocate without an initial value so nothing is built on the stack
   --  (a 37 MB aggregate there raises Storage_Error), then read into it.
   function Read_Vector (F : File_Type; Length : Positive) return Vector_Access
   is
      Result : constant Vector_Access := new Vector (0 .. Length - 1);
   begin
      Read_Into
        (F, Result.all'Address, Stream_Element_Offset (Length) * Real_Bytes);
      return Result;
   end Read_Vector;

   function Read_Matrix
     (F : File_Type; Rows, Cols : Positive) return Matrix_Access
   is
      Result : constant Matrix_Access :=
        new Matrix (0 .. Rows - 1, 0 .. Cols - 1);
   begin
      Read_Into
        (F, Result.all'Address,
         Stream_Element_Offset (Rows) * Stream_Element_Offset (Cols)
           * Real_Bytes);
      return Result;
   end Read_Matrix;

   procedure Set_Norm
     (LW : in out Layer_Weights; T : Norm_Tensor; V : Vector_Access) is
   begin
      case T is
         when RMS_Att => LW.RMS_Att := V;
         when RMS_FFN => LW.RMS_FFN := V;
      end case;
   end Set_Norm;

   procedure Set_Weight
     (LW : in out Layer_Weights; T : Matrix_Tensor; M : Matrix_Access) is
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
   end Set_Weight;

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
         end if;
      end return;
   end Decode;

   procedure Read_Weights (F : File_Type; C : Config; W : out Weights) is
   begin
      W.Token_Embedding := Read_Matrix (F, C.Vocab_Size, C.Dim);
      W.Layers := new Layer_Array (0 .. C.N_Layers - 1);

      for T of File_Order loop
         for LW of W.Layers.all loop
            if T in Norm_Tensor then
               Set_Norm (LW, T, Read_Vector (F, C.Dim));
            else
               Set_Weight (LW, T, Read_Matrix (F, Rows (C, T), Cols (C, T)));
            end if;
         end loop;
      end loop;

      W.RMS_Final := Read_Vector (F, C.Dim);

      --  run.c computes RoPE on the fly and steps over the stored tables.
      Set_Index (F, Index (F) + Count (Rope_Skip (C) * Real_Bytes));

      W.Classifier :=
        (if C.Shared_Classifier then W.Token_Embedding
         else Read_Matrix (F, C.Vocab_Size, C.Dim));
   end Read_Weights;

   procedure Load (Path : String; Result : out Checkpoint) is
      F   : File_Type;
      Raw : Raw_Header;
   begin
      Open (F, In_File, Path);
      Read_Into (F, Raw'Address, Header_Bytes);
      Result.Cfg := Decode (Raw);

      --  Check the size before allocating anything, so a file that is not
      --  a checkpoint fails here instead of in a huge allocation.
      if Expected_Bytes (Result.Cfg) /= Long_Long_Integer (Size (F)) then
         raise Format_Error with
           "header implies" & Long_Long_Integer'Image
             (Expected_Bytes (Result.Cfg))
           & " bytes but the file has" & Count'Image (Size (F));
      end if;

      Read_Weights (F, Result.Cfg, Result.W);

      --  And after reading: the reader must have consumed every byte.
      if Index (F) /= Size (F) + 1 then
         raise Format_Error with
           "loader stopped at byte" & Count'Image (Index (F) - 1)
           & " of" & Count'Image (Size (F));
      end if;

      Close (F);
   exception
      when others =>
         if Is_Open (F) then
            Close (F);
         end if;
         raise;
   end Load;

end Llamada.Model;
