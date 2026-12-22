with Ada.Directories;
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

   --  The shard at Path, little-endian uint16 ids, into Into, which
   --  holds exactly as many.
   procedure Read_Into (Path : String; Into : out Id_Array) is
      Bytes : Byte_Array_Access;
   begin
      Read_Bytes (Path, Bytes);
      if Bytes'Length /= 2 * Stream_Element_Offset (Into'Length) then
         Free (Bytes);
         raise Format_Error with Path & ": changed size while being read";
      end if;
      for K in Into'Range loop
         declare
            Low : constant Stream_Element_Offset :=
              Bytes'First + 2 * Stream_Element_Offset (K - Into'First);
         begin
            Into (K) := Unsigned_16 (Bytes (Low))
              + 256 * Unsigned_16 (Bytes (Low + 1));
         end;
      end loop;
      Free (Bytes);
   end Read_Into;

   --  How many ids the shard at Path holds.
   function Shard_Ids (Path : String) return Long_Long_Integer is
      Size : constant Long_Long_Integer :=
        Long_Long_Integer (Ada.Directories.Size (Path));
   begin
      if Size mod 2 /= 0 then
         raise Format_Error with Path & ": not a whole number of uint16 ids";
      end if;
      return Size / 2;
   end Shard_Ids;

   procedure Read_Shard (Path : String; Ids : out Id_Array_Ref) is
      N : constant Long_Long_Integer := Shard_Ids (Path);
   begin
      if N > Long_Long_Integer (Natural'Last) then
         raise Format_Error with Path & ": too big";
      end if;
      Ids := new Id_Array (0 .. Natural (N) - 1);
      Read_Into (Path, Ids.all);
   end Read_Shard;

   procedure Read_Windows
     (Path        : String;
      Max_Seq_Len : out Positive;
      Starts      : out Start_Array_Ref;
      Shards      : out Shard_List)
   is
      use Ada.Text_IO;

      Header  : constant String := "max_seq_len ";
      Named   : constant String := "shard ";
      File    : File_Type;
      Lines   : Natural := 0;  --  windows
      K       : Natural := 0;  --  the windows read so far
      --  The shard of the windows being read (0 before any is named), the
      --  name a "shard" line gave for the windows after it, if none has
      --  followed yet, and the first window of the run being read.
      Shard   : Natural := 0;
      Pending : Name_Vectors.Vector;
      First   : Positive := 1;

      function Is_Shard_Line (S : String) return Boolean is
        (S'Length >= Named'Length
         and then S (S'First .. S'First + Named'Length - 1) = Named);

      --  The run of windows First .. K, in Shard, is over.
      procedure End_Run is
      begin
         if Shard /= 0 and then K >= First then
            Shards.Runs.Append ((Shard => Shard, First => First, Last => K));
         end if;
         First := K + 1;
      end End_Run;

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
         Line : constant String := Get_Line (File);
         Rest : constant Natural := Line'First + Header'Length;
      begin
         if Line'Length <= Header'Length
           or else Line (Line'First .. Rest - 1) /= Header
           or else Number (Line (Rest .. Line'Last)) = 0
         then
            raise Format_Error with
              Path & ": no ""max_seq_len <n>"" line first";
         end if;
         Max_Seq_Len := Number (Line (Rest .. Line'Last));
      end;
      while not End_Of_File (File) loop
         if not Is_Shard_Line (Get_Line (File)) then
            Lines := Lines + 1;
         end if;
      end loop;
      Reset (File);
      Skip_Line (File);
      Starts := new Start_Array (1 .. Lines);
      Shards := (others => <>);
      while not End_Of_File (File) loop
         declare
            Line : constant String := Get_Line (File);
         begin
            if Is_Shard_Line (Line) then
               if Line'Length = Named'Length then
                  raise Format_Error with
                    Path & ": a ""shard"" line without a name";
               elsif Shard = 0 and then K > 0 then
                  raise Format_Error with
                    Path & ": windows before its first ""shard"" line";
               end if;
               Pending.Clear;
               Pending.Append (Line (Line'First + Named'Length .. Line'Last));
            else
               if not Pending.Is_Empty then
                  --  The first window after a "shard" line.
                  End_Run;
                  Shard := Shards.Names.Find_Index (Pending (1));
                  if Shard = Name_Vectors.No_Index then
                     Shards.Names.Append (Pending (1));
                     Shard := Shards.Names.Last_Index;
                  end if;
                  Pending.Clear;
               end if;
               K := K + 1;
               Starts (K) := Number (Line);
            end if;
         end;
      end loop;
      End_Run;
      Close (File);
   end Read_Windows;

   procedure Read_Shards
     (Where       : String;
      Windows     : String;
      Max_Seq_Len : Positive;
      Shards      : Shard_List;
      Starts      : Start_Array;
      Offsets     : out Offset_Array_Ref;
      Ids         : out Id_Array_Ref)
   is
      use type Ada.Directories.File_Kind;

      Is_Folder : constant Boolean :=
        Ada.Directories.Exists (Where)
        and then Ada.Directories.Kind (Where) = Ada.Directories.Directory;

      --  Window K, of the file's, must end within a shard of N ids.
      procedure Within (K : Positive; N : Long_Long_Integer; Name : String)
      is
      begin
         if Long_Long_Integer (Starts (K)) + Long_Long_Integer (Max_Seq_Len)
           + 1 > N
         then
            raise Format_Error with
              Windows & ": window" & K'Image & " at" & Starts (K)'Image
              & " runs past " & Name & "'s" & N'Image & " ids";
         end if;
      end Within;
   begin
      Offsets := new Offset_Array'(Offset_Array (Starts));
      if Shards.Names.Is_Empty then
         if Is_Folder then
            raise Format_Error with
              Windows & " names no shard: give the shard it was made"
              & " from, not the folder " & Where;
         end if;
         Read_Shard (Where, Ids);
         for K in Starts'Range loop
            Within (K, Long_Long_Integer (Ids'Length), Where);
         end loop;
         return;
      elsif not Is_Folder then
         raise Format_Error with
           Windows & " names its shards: give the folder that holds them,"
           & " not " & Where;
      end if;

      declare
         Count : constant Positive := Shards.Names.Last_Index;
         Paths : array (1 .. Count) of String_Access;
         Size  : array (1 .. Count) of Long_Long_Integer;
         Base  : array (1 .. Count) of Long_Long_Integer;
         Total : Long_Long_Integer := 0;
      begin
         for S in 1 .. Count loop
            Paths (S) := new String'
              (Ada.Directories.Compose (Where, Shards.Names (S)));
            if not Ada.Directories.Exists (Paths (S).all) then
               raise Format_Error with
                 Paths (S).all & ": no such shard (" & Windows
                 & " names it)";
            end if;
            Size (S) := Shard_Ids (Paths (S).all);
            Base (S) := Total;
            Total := Total + Size (S);
         end loop;
         if Total - 1 > Long_Long_Integer (Natural'Last) then
            raise Format_Error with
              Windows & ": its shards hold" & Total'Image
              & " ids, more than llamada can index";
         end if;
         --  Every window within its shard before any is read.
         for R of Shards.Runs loop
            for K in R.First .. R.Last loop
               Within (K, Size (R.Shard), Shards.Names (R.Shard));
            end loop;
         end loop;
         Ids := new Id_Array (0 .. Natural (Total) - 1);
         for S in 1 .. Count loop
            Read_Into
              (Paths (S).all,
               Ids (Natural (Base (S))
                    .. Natural (Base (S) + Size (S)) - 1));
         end loop;
         for R of Shards.Runs loop
            for K in R.First .. R.Last loop
               Offsets (K) := Natural (Base (R.Shard)) + Starts (K);
            end loop;
         end loop;
         for P of Paths loop
            Free (P);
         end loop;
      end;
   end Read_Shards;

end Llamada.Data;
