with Ada.Exceptions;
with Ada.Strings.Fixed;
with Ada.Unchecked_Conversion;
with Interfaces.C;
with Interfaces.C.Strings;

package body Llamada.CUDA is

   use Interfaces.C;
   use type System.Address;

   subtype Address is System.Address;

   --  Windows' own loader (kernel32), linked as every Windows program is.
   function Load_Library (Name : char_array) return Address
     with Import, Convention => Stdcall, External_Name => "LoadLibraryA";
   function Get_Proc_Address
     (Library : Address; Name : char_array) return Address
     with Import, Convention => Stdcall, External_Name => "GetProcAddress";

   --  The driver's functions, as cuda.h declares them (64-bit: CUdevice
   --  int, CUdeviceptr unsigned long long, the handles pointers).
   type Result is new int;

   type Init_Access is access function (Flags : unsigned) return Result
     with Convention => C;
   type Version_Access is access function (V : access int) return Result
     with Convention => C;
   type Device_Get_Access is access function
     (Device : access int; Ordinal : int) return Result
     with Convention => C;
   type Device_Name_Access is access function
     (Name : out char_array; Length : int; Device : int) return Result
     with Convention => C;
   type Attribute_Access is access function
     (V : access int; Attribute : int; Device : int) return Result
     with Convention => C;
   type Context_Create_Access is access function
     (Context : access Address; Flags : unsigned; Device : int)
      return Result
     with Convention => C;
   type Module_Load_Access is access function
     (M       : access Address;
      Image   : Address;
      Count   : unsigned;
      Options : Address;
      Values  : Address) return Result
     with Convention => C;
   type Get_Function_Access is access function
     (F : access Address; M : Address; Name : char_array) return Result
     with Convention => C;
   type Alloc_Access is access function
     (P : access Device_Pointer; Bytes : size_t) return Result
     with Convention => C;
   type Free_Access is access function (P : Device_Pointer) return Result
     with Convention => C;
   type To_Device_Access is access function
     (Destination : Device_Pointer;
      Source      : Address;
      Bytes       : size_t;
      On          : Address) return Result
     with Convention => C;
   type From_Device_Access is access function
     (Destination : Address;
      Source      : Device_Pointer;
      Bytes       : size_t;
      On          : Address) return Result
     with Convention => C;
   type Memset_Access is access function
     (Destination : Device_Pointer;
      Value       : unsigned;
      Count       : size_t;
      On          : Address) return Result
     with Convention => C;
   type Stream_Create_Access is access function
     (S : access Address; Flags : unsigned) return Result
     with Convention => C;
   type Stream_Synchronize_Access is access function
     (S : Address) return Result
     with Convention => C;
   type Launch_Access is access function
     (F                                  : Address;
      Grid_X, Grid_Y, Grid_Z             : unsigned;
      Block_X, Block_Y, Block_Z          : unsigned;
      Shared_Bytes                       : unsigned;
      Stream                             : Address;
      Parameters                         : Address;
      Extra                              : Address) return Result
     with Convention => C;
   type Set_Current_Access is access function (C : Address) return Result
     with Convention => C;
   type Error_Name_Access is access function
     (Error : Result; Name : access Interfaces.C.Strings.chars_ptr)
      return Result
     with Convention => C;

   function To_Init is new Ada.Unchecked_Conversion
     (Address, Init_Access);
   function To_Version is new Ada.Unchecked_Conversion
     (Address, Version_Access);
   function To_Device_Get is new Ada.Unchecked_Conversion
     (Address, Device_Get_Access);
   function To_Device_Name is new Ada.Unchecked_Conversion
     (Address, Device_Name_Access);
   function To_Attribute is new Ada.Unchecked_Conversion
     (Address, Attribute_Access);
   function To_Context_Create is new Ada.Unchecked_Conversion
     (Address, Context_Create_Access);
   function To_Module_Load is new Ada.Unchecked_Conversion
     (Address, Module_Load_Access);
   function To_Get_Function is new Ada.Unchecked_Conversion
     (Address, Get_Function_Access);
   function To_Alloc is new Ada.Unchecked_Conversion
     (Address, Alloc_Access);
   function To_Free is new Ada.Unchecked_Conversion
     (Address, Free_Access);
   function To_To_Device is new Ada.Unchecked_Conversion
     (Address, To_Device_Access);
   function To_From_Device is new Ada.Unchecked_Conversion
     (Address, From_Device_Access);
   function To_Memset is new Ada.Unchecked_Conversion
     (Address, Memset_Access);
   function To_Stream_Create is new Ada.Unchecked_Conversion
     (Address, Stream_Create_Access);
   function To_Stream_Synchronize is new Ada.Unchecked_Conversion
     (Address, Stream_Synchronize_Access);
   function To_Launch is new Ada.Unchecked_Conversion
     (Address, Launch_Access);
   function To_Set_Current is new Ada.Unchecked_Conversion
     (Address, Set_Current_Access);
   function To_Error_Name is new Ada.Unchecked_Conversion
     (Address, Error_Name_Access);

   Init           : Init_Access;
   Version        : Version_Access;
   Device_Get     : Device_Get_Access;
   Device_Name_Of : Device_Name_Access;
   Attribute      : Attribute_Access;
   Context_Create : Context_Create_Access;
   Module_Load    : Module_Load_Access;
   Get_Function   : Get_Function_Access;
   Alloc          : Alloc_Access;
   Free_Memory    : Free_Access;
   To_Device      : To_Device_Access;
   From_Device    : From_Device_Access;
   Memset         : Memset_Access;
   Stream_Create  : Stream_Create_Access;
   Stream_Sync    : Stream_Synchronize_Access;
   Launch_Kernel  : Launch_Access;
   Set_Current    : Set_Current_Access;
   Error_Name     : Error_Name_Access;

   Opened  : Boolean := False;
   Device  : aliased int := 0;
   Context : aliased Address := System.Null_Address;

   function Trim (S : String) return String is
     (Ada.Strings.Fixed.Trim (S, Ada.Strings.Both));

   --  Raise CUDA_Error naming the call and the driver's name for R.
   procedure Check (R : Result; Call : String) is
      Name : aliased Interfaces.C.Strings.chars_ptr;
   begin
      if R /= 0 then
         if Error_Name /= null and then Error_Name (R, Name'Access) = 0 then
            raise CUDA_Error with
              Call & ": " & Interfaces.C.Strings.Value (Name);
         else
            raise CUDA_Error with Call & ": error" & R'Image;
         end if;
      end if;
   end Check;

   procedure Open is
      Library : Address;

      function Entry_Point (Name : String) return Address is
         A : constant Address := Get_Proc_Address (Library, To_C (Name));
      begin
         if A = System.Null_Address then
            raise No_GPU with "nvcuda.dll has no " & Name
              & ": the NVIDIA driver is too old";
         end if;
         return A;
      end Entry_Point;

      Count : aliased int;
   begin
      if Opened then
         return;
      end if;
      Library := Load_Library (To_C ("nvcuda.dll"));
      if Library = System.Null_Address then
         raise No_GPU with "no nvcuda.dll: no NVIDIA driver is installed";
      end if;
      Init := To_Init (Entry_Point ("cuInit"));
      Version := To_Version (Entry_Point ("cuDriverGetVersion"));
      Device_Get := To_Device_Get (Entry_Point ("cuDeviceGet"));
      Device_Name_Of := To_Device_Name (Entry_Point ("cuDeviceGetName"));
      Attribute := To_Attribute (Entry_Point ("cuDeviceGetAttribute"));
      Context_Create := To_Context_Create (Entry_Point ("cuCtxCreate_v2"));
      Module_Load := To_Module_Load (Entry_Point ("cuModuleLoadDataEx"));
      Get_Function := To_Get_Function (Entry_Point ("cuModuleGetFunction"));
      Alloc := To_Alloc (Entry_Point ("cuMemAlloc_v2"));
      Free_Memory := To_Free (Entry_Point ("cuMemFree_v2"));
      To_Device := To_To_Device (Entry_Point ("cuMemcpyHtoDAsync_v2"));
      From_Device := To_From_Device (Entry_Point ("cuMemcpyDtoHAsync_v2"));
      Memset := To_Memset (Entry_Point ("cuMemsetD32Async"));
      Stream_Create := To_Stream_Create (Entry_Point ("cuStreamCreate"));
      Stream_Sync :=
        To_Stream_Synchronize (Entry_Point ("cuStreamSynchronize"));
      Launch_Kernel := To_Launch (Entry_Point ("cuLaunchKernel"));
      Set_Current := To_Set_Current (Entry_Point ("cuCtxSetCurrent"));
      Error_Name := To_Error_Name (Entry_Point ("cuGetErrorName"));

      declare
         R : constant Result := Init (0);
      begin
         --  CUDA_ERROR_NO_DEVICE: the driver is there but sees no device
         --  (none, or CUDA_VISIBLE_DEVICES hides them all).
         if R = 100 then
            raise No_GPU with "the NVIDIA driver finds no device";
         end if;
         Check (R, "cuInit");
      end;
      --  cuDeviceGetCount (int *) has cuDriverGetVersion's profile.
      Check
        (To_Version (Entry_Point ("cuDeviceGetCount")) (Count'Access),
         "cuDeviceGetCount");
      if Count = 0 then
         raise No_GPU with "the NVIDIA driver finds no device";
      end if;
      Check (Device_Get (Device'Access, 0), "cuDeviceGet");
      --  CU_CTX_SCHED_BLOCKING_SYNC: a task waiting for the device sleeps
      --  rather than spinning on a processor the other tasks need.
      Check (Context_Create (Context'Access, 4, Device), "cuCtxCreate");
      Opened := True;
   end Open;

   function Is_Open return Boolean is (Opened);

   procedure Attach is
   begin
      Check (Set_Current (Context), "cuCtxSetCurrent");
   end Attach;

   function Device_Name return String is
      Name : char_array (0 .. 255);
   begin
      Check (Device_Name_Of (Name, Name'Length, Device), "cuDeviceGetName");
      return To_Ada (Name);
   end Device_Name;

   function Compute_Capability return String is
      Major, Minor : aliased int;
   begin
      --  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and _MINOR.
      Check (Attribute (Major'Access, 75, Device), "cuDeviceGetAttribute");
      Check (Attribute (Minor'Access, 76, Device), "cuDeviceGetAttribute");
      return Trim (Major'Image) & "." & Trim (Minor'Image);
   end Compute_Capability;

   function Driver_Version return Natural is
      V : aliased int;
   begin
      Check (Version (V'Access), "cuDriverGetVersion");
      return Natural (V);
   end Driver_Version;

   procedure Load (PTX : String; M : out Module) is
      Source : aliased constant char_array := To_C (PTX);
      Log    : aliased char_array (0 .. 16_383) := (others => nul);
      --  CU_JIT_ERROR_LOG_BUFFER and its size: the compiler's errors.
      type Option_Array is array (1 .. 2) of int
        with Convention => C;
      type Value_Array is array (1 .. 2) of Address
        with Convention => C;
      function Size_Value is new Ada.Unchecked_Conversion
        (size_t, Address);
      Options : aliased constant Option_Array := (5, 6);
      Values  : aliased constant Value_Array :=
        (Log'Address, Size_Value (Log'Length));
      Handle  : aliased Address;
      R       : Result;
   begin
      R := Module_Load
        (Handle'Access, Source'Address, 2, Options'Address, Values'Address);
      if R /= 0 then
         declare
            Text : constant String := To_Ada (Log);
         begin
            Check (R, "cuModuleLoadDataEx");
         exception
            when E : CUDA_Error =>
               raise CUDA_Error with
                 Ada.Exceptions.Exception_Message (E) & ": " & Text;
         end;
      end if;
      M := Module (Handle);
   end Load;

   function Get (M : Module; Name : String) return Kernel is
      F : aliased Address;
   begin
      Check (Get_Function (F'Access, Address (M), To_C (Name)),
             "cuModuleGetFunction " & Name);
      return Kernel (F);
   end Get;

   procedure Allocate (B : out Buffer; Bytes : Positive) is
      P : aliased Device_Pointer;
   begin
      Check (Alloc (P'Access, size_t (Bytes)), "cuMemAlloc");
      B := (Pointer => P, Bytes => Bytes, Borrowed => False);
   end Allocate;

   procedure Free (B : in out Buffer) is
   begin
      if B.Pointer /= 0 then
         Check (Free_Memory (B.Pointer), "cuMemFree");
      end if;
      B := (Pointer => 0, Bytes => 0, Borrowed => False);
   end Free;

   function Pointer (B : Buffer) return Device_Pointer is (B.Pointer);
   function Size (B : Buffer) return Natural is (B.Bytes);

   function Part (B : Buffer; Offset, Bytes : Natural) return Buffer is
     ((Pointer => B.Pointer + Device_Pointer (Offset), Bytes => Bytes,
       Borrowed => True));

   function Is_Part (B : Buffer) return Boolean is (B.Borrowed);

   procedure Create (S : out Stream) is
      Handle : aliased Address;
   begin
      --  CU_STREAM_NON_BLOCKING: no waiting on the default stream.
      Check (Stream_Create (Handle'Access, 1), "cuStreamCreate");
      S := Stream (Handle);
   end Create;

   --  Copies on a stream from pageable host memory: HtoD returns once the
   --  host memory is staged, DtoH once the copy is done; either way the
   --  stream runs them in order with its kernels.
   procedure Copy_To_Device
     (B      : Buffer;
      From   : System.Address;
      Bytes  : Natural;
      On     : Stream := Null_Stream;
      Offset : Natural := 0) is
   begin
      if Bytes > 0 then
         Check
           (To_Device
              (B.Pointer + Device_Pointer (Offset), From, size_t (Bytes),
               Address (On)),
            "cuMemcpyHtoDAsync");
      end if;
   end Copy_To_Device;

   procedure Copy_From_Device
     (To     : System.Address;
      B      : Buffer;
      Bytes  : Natural;
      On     : Stream := Null_Stream;
      Offset : Natural := 0) is
   begin
      if Bytes > 0 then
         Check
           (From_Device
              (To, B.Pointer + Device_Pointer (Offset), size_t (Bytes),
               Address (On)),
            "cuMemcpyDtoHAsync");
         Check (Stream_Sync (Address (On)), "cuStreamSynchronize");
      end if;
   end Copy_From_Device;

   procedure Zero (B : Buffer; Bytes : Natural; On : Stream := Null_Stream) is
   begin
      if Bytes > 0 then
         Check (Memset (B.Pointer, 0, size_t (Bytes / 4), Address (On)),
                "cuMemsetD32Async");
      end if;
   end Zero;

   procedure Synchronize (On : Stream) is
   begin
      Check (Stream_Sync (Address (On)), "cuStreamSynchronize");
   end Synchronize;

   procedure Launch
     (K         : Kernel;
      Blocks    : Positive;
      Threads   : Positive;
      Arguments : Argument_List;
      Blocks_Y  : Positive := 1;
      On        : Stream := Null_Stream;
      Wait      : Boolean := True)
   is
      type Address_Array is array (Arguments'Range) of Address
        with Convention => C;
      Parameters : aliased Address_Array;
   begin
      for I in Arguments'Range loop
         Parameters (I) := Arguments (I);
      end loop;
      Check
        (Launch_Kernel
           (Address (K),
            unsigned (Blocks), unsigned (Blocks_Y), 1,
            unsigned (Threads), 1, 1,
            0, Address (On), Parameters'Address, System.Null_Address),
         "cuLaunchKernel");
      if Wait then
         Check (Stream_Sync (Address (On)), "cuStreamSynchronize");
      end if;
   end Launch;

end Llamada.CUDA;
