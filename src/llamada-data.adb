with Ada.Streams.Stream_IO;
with Ada.Text_IO;
with Ada.Unchecked_Deallocation;

with Llamada.Parallel_For;

package body Llamada.Data is

   use Ada.Streams;
   use Interfaces;

   type String_Access is access String;
   type Byte_Array_Access is access Stream_Element_Array;
   type Token_Array_Ref is access Token_Array;

   procedure Free is new Ada.Unchecked_Deallocation (String, String_Access);
   procedure Free is new Ada.Unchecked_Deallocation
     (Stream_Element_Array, Byte_Array_Access);
   procedure Free is new Ada.Unchecked_Deallocation
     (Token_Array, Token_Array_Ref);

   --  A whole file's bytes, Bytes (1) its first.
   procedure Read_Bytes (Path : String; Bytes : out Byte_Array_Access) is
      use Ada.Streams.Stream_IO;
      File : File_Type;
      Last : Stream_Element_Offset;
   begin
      Open (File, In_File, Path);
      if Size (File) > Count (Natural'Last) then
         raise Format_Error with Path & ": too big";
      end if;
      Bytes := new Stream_Element_Array (1 .. Stream_Element_Offset
                                                (Size (File)));
      Read (File, Bytes.all, Last);
      Close (File);
      if Last /= Bytes'Last then
         raise Format_Error with Path & ": could not read it whole";
      end if;
   end Read_Bytes;

   procedure Pretokenize
     (T       : Tokenizer.Tokenizer;
      Stories : String;
      Shard   : String;
      Workers : Positive;
      Count   : out Natural;
      Ids     : out Natural)
   is
      Bytes : Byte_Array_Access;
      Text  : String_Access;

      --  Story K is Text (First (K) .. Last (K)), its NUL left out.
      type Span is record
         First : Positive;
         Last  : Natural;
      end record;
      type Span_Array is array (Positive range <>) of Span;
      type Span_Array_Ref is access Span_Array;
      type Result_Array is array (Positive range <>) of Token_Array_Ref;
      type Result_Array_Ref is access Result_Array;

      Spans   : Span_Array_Ref;
      Results : Result_Array_Ref;

      procedure Work (Item : Positive; Worker : Positive) is
         pragma Unreferenced (Worker);
         Story  : String renames
           Text (Spans (Item).First .. Spans (Item).Last);
         --  run.c's tokens[]: strlen (text) + 3 suffices (generate ()).
         Buffer : Token_Array (1 .. Story'Length + 3);
         Used   : Natural;
      begin
         Tokenizer.Encode (T, Story, True, False, Buffer, Used);
         Results (Item) := new Token_Array'(Buffer (1 .. Used));
      end Work;

      procedure Encode_All is new Llamada.Parallel_For (Work);
   begin
      Read_Bytes (Stories, Bytes);
      Text := new String (1 .. Bytes'Length);
      for K in Text'Range loop
         Text (K) := Character'Val (Bytes (Stream_Element_Offset (K)));
      end loop;
      Free (Bytes);
      if Text'Length > 0 and then Text (Text'Last) /= ASCII.NUL then
         raise Format_Error with Stories & ": the last story has no NUL";
      end if;

      Count := 0;
      for C of Text.all loop
         if C = ASCII.NUL then
            Count := Count + 1;
         end if;
      end loop;
      Spans := new Span_Array (1 .. Count);
      declare
         K    : Natural := 0;
         From : Positive := Text'First;
      begin
         for I in Text'Range loop
            if Text (I) = ASCII.NUL then
               K := K + 1;
               Spans (K) := (First => From, Last => I - 1);
               From := I + 1;
            end if;
         end loop;
      end;

      Results := new Result_Array (1 .. Count);
      Encode_All (Count, Workers);

      --  In story order, two bytes an id, the low byte first.
      declare
         use Ada.Streams.Stream_IO;
         File   : File_Type;
         Buffer : Stream_Element_Array (1 .. 2 ** 16);
         Used   : Stream_Element_Offset := 0;
      begin
         Create (File, Out_File, Shard);
         Ids := 0;
         for R of Results.all loop
            for Id of R.all loop
               if Id > Natural (Unsigned_16'Last) then
                  raise Format_Error with
                    "token id" & Natural'Image (Id)
                    & " does not fit in a uint16";
               end if;
               Buffer (Used + 1) := Stream_Element (Id mod 256);
               Buffer (Used + 2) := Stream_Element (Id / 256);
               Used := Used + 2;
               if Used = Buffer'Last then
                  Write (File, Buffer);
                  Used := 0;
               end if;
            end loop;
            Ids := Ids + R'Length;
            Free (R);
         end loop;
         Write (File, Buffer (1 .. Used));
         Close (File);
      end;
      Free (Text);
   end Pretokenize;

   procedure Read_Shard (Path : String; Ids : out Id_Array_Ref) is
      Bytes : Byte_Array_Access;
   begin
      Read_Bytes (Path, Bytes);
      if Bytes'Length mod 2 /= 0 then
         raise Format_Error with Path & ": not a whole number of uint16 ids";
      end if;
      Ids := new Id_Array (0 .. Natural (Bytes'Length / 2) - 1);
      for K in Ids'Range loop
         declare
            Low : constant Stream_Element_Offset :=
              Bytes'First + 2 * Stream_Element_Offset (K);
         begin
            Ids (K) := Unsigned_16 (Bytes (Low))
              + 256 * Unsigned_16 (Bytes (Low + 1));
         end;
      end loop;
      Free (Bytes);
   end Read_Shard;

   procedure Read_Windows
     (Path        : String;
      Max_Seq_Len : out Positive;
      Starts      : out Start_Array_Ref)
   is
      use Ada.Text_IO;

      Header : constant String := "max_seq_len ";
      File   : File_Type;
      Lines  : Natural := 0;

      function Number (S : String) return Natural is
      begin
         return Natural'Value (S);
      exception
         when Constraint_Error =>
            raise Format_Error with
              Path & ": """ & S & """ is not a window start";
      end Number;
   begin
      Open (File, In_File, Path);
      declare
         First : constant String := Get_Line (File);
         Rest  : constant Natural := First'First + Header'Length;
      begin
         if First'Length <= Header'Length
           or else First (First'First .. Rest - 1) /= Header
           or else Number (First (Rest .. First'Last)) = 0
         then
            raise Format_Error with
              Path & ": no ""max_seq_len <n>"" line first";
         end if;
         Max_Seq_Len := Number (First (Rest .. First'Last));
      end;
      while not End_Of_File (File) loop
         Skip_Line (File);
         Lines := Lines + 1;
      end loop;
      Reset (File);
      Skip_Line (File);
      Starts := new Start_Array (1 .. Lines);
      for S of Starts.all loop
         S := Number (Get_Line (File));
      end loop;
      Close (File);
   end Read_Windows;

end Llamada.Data;
