with Interfaces;
with System;

--  The little of NVIDIA's CUDA driver API (nvcuda.dll) that llamada uses:
--  device 0, a context on it, modules of PTX (which the driver compiles
--  for the device when they are loaded), device memory and kernel launches.
--
--  nvcuda.dll is loaded when Open is called, not linked: a program that
--  never calls Open runs where there is no NVIDIA driver.  A context is
--  current only in the tasks that made it current: Open's task, and any
--  that call Attach.  The driver's calls are safe from several tasks at
--  once.
package Llamada.CUDA is

   --  Open found no nvcuda.dll, or no device; the message says which.
   No_GPU : exception;

   --  A driver call failed.  The message names the call and the driver's
   --  name for the error; for a module the driver rejected, its log too.
   CUDA_Error : exception;

   --  Load the driver, initialize it, and make a context on device 0.
   --  Raises No_GPU or CUDA_Error.  Once open, calling it does nothing.
   procedure Open;

   function Is_Open return Boolean;

   --  Make the context current in the calling task, so that it can use the
   --  GPU too.  Cheap enough to call before each use.
   procedure Attach
     with Pre => Is_Open;

   --  The device's name, its compute capability ("8.9"), and the driver
   --  API's version (13050 for 13.5).
   function Device_Name return String
     with Pre => Is_Open;
   function Compute_Capability return String
     with Pre => Is_Open;
   function Driver_Version return Natural
     with Pre => Is_Open;

   type Module is private;
   type Kernel is private;

   --  Compile and load PTX source (one or more .entry kernels).
   procedure Load (PTX : String; M : out Module)
     with Pre => Is_Open;

   --  The kernel named Name in M.
   function Get (M : Module; Name : String) return Kernel
     with Pre => Is_Open;

   --  A device address, as kernels take them.
   type Device_Pointer is new Interfaces.Unsigned_64;

   type Buffer is private;

   --  Device memory of Bytes bytes, uninitialized.
   procedure Allocate (B : out Buffer; Bytes : Positive)
     with Pre => Is_Open;
   procedure Free (B : in out Buffer)
     with Pre => Is_Open and then not Is_Part (B);

   function Pointer (B : Buffer) return Device_Pointer;
   function Size (B : Buffer) return Natural;

   --  The Bytes bytes of B from byte Offset on: the same device memory, not
   --  a copy, so that what is written into the one is in the other (as
   --  run.c writes a position's key straight into its cache row).  A part
   --  is never freed: only B is.
   function Part (B : Buffer; Offset, Bytes : Natural) return Buffer
     with Pre  => Offset <= Size (B) and then Bytes <= Size (B) - Offset,
          Post => Is_Part (Part'Result) and then Size (Part'Result) = Bytes;

   function Is_Part (B : Buffer) return Boolean;

   --  A queue of work on the device, as a task uses one: what is put on a
   --  stream runs in order, and apart from other streams.  The null
   --  stream is the driver's default one, shared by everything.
   type Stream is private;
   Null_Stream : constant Stream;

   procedure Create (S : out Stream)
     with Pre => Is_Open;

   --  Copy Bytes bytes from host memory at From to B at byte Offset, or
   --  from B at Offset to host memory at To, on stream On; both return
   --  once the host memory may be used again.
   procedure Copy_To_Device
     (B      : Buffer;
      From   : System.Address;
      Bytes  : Natural;
      On     : Stream := Null_Stream;
      Offset : Natural := 0)
     with Pre => Is_Open and then Offset <= Size (B)
                 and then Bytes <= Size (B) - Offset;
   procedure Copy_From_Device
     (To     : System.Address;
      B      : Buffer;
      Bytes  : Natural;
      On     : Stream := Null_Stream;
      Offset : Natural := 0)
     with Pre => Is_Open and then Offset <= Size (B)
                 and then Bytes <= Size (B) - Offset;

   --  Set the first Bytes / 4 floats of B to 0.0, on stream On.
   procedure Zero (B : Buffer; Bytes : Natural; On : Stream := Null_Stream)
     with Pre => Is_Open and then Bytes <= Size (B) and then Bytes mod 4 = 0;

   --  Wait until everything put on stream On has run.
   procedure Synchronize (On : Stream)
     with Pre => Is_Open;

   --  A launch's arguments: the address of each argument's value, in the
   --  order the kernel declares its parameters (a Device_Pointer for a
   --  .u64 address, an Interfaces.Unsigned_32 for a .u32).
   type Argument_List is array (Positive range <>) of System.Address;

   --  Run K on Blocks by Blocks_Y blocks of Threads threads, on stream
   --  On, and wait for it to finish, or with Wait false, return once it
   --  is queued (the arguments' values are taken then): the stream runs
   --  it after what was put on it before, and before what comes after.
   procedure Launch
     (K         : Kernel;
      Blocks    : Positive;
      Threads   : Positive;
      Arguments : Argument_List;
      Blocks_Y  : Positive := 1;
      On        : Stream := Null_Stream;
      Wait      : Boolean := True)
     with Pre => Is_Open;

private

   type Module is new System.Address;
   type Kernel is new System.Address;

   type Buffer is record
      Pointer  : Device_Pointer := 0;
      Bytes    : Natural := 0;
      Borrowed : Boolean := False;  --  a Part of another Buffer
   end record;

   type Stream is new System.Address;
   Null_Stream : constant Stream := Stream (System.Null_Address);

end Llamada.CUDA;
