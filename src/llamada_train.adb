with Ada.Characters.Handling;
with Ada.Command_Line;
with Ada.Containers.Indefinite_Vectors;
with Ada.Directories;
with Ada.Exceptions;
with Ada.IO_Exceptions;
with Ada.Real_Time;
with Ada.Strings.Fixed;
with Ada.Text_IO;
with Ada.Unchecked_Conversion;
with Interfaces;
with System.Multiprocessors;

with Llamada.Data;
with Llamada.Engine;
with Llamada.CUDA;
with Llamada.Evaluation;
with Llamada.GPU;
with Llamada.Math;
with Llamada.Model;
with Llamada.Shapes;
with Llamada.Tokenizer;
with Llamada.Trainer;
with Llamada.Training;

--  llama2.c's training scripts on llamada's engine, so far their data, the
--  evaluation and the training loop (README: Training data):
--
--    llamada_train pretokenize <checkpoint.bin> <tokenizer.bin> <stories>
--                              <shard.bin> [-j <tasks>]
--
--  tinystories.py's pretokenize for one shard, with run.c's encode ()
--  (Llamada.Data.Pretokenize); the checkpoint gives the vocabulary's size,
--  as run.c takes it.
--
--    llamada_train windows <shard.bin | folder> <windows.txt>
--
--  The ids of each window of a windows file, as training reads them:
--  "window <k> ids <id> ..." (scripts/check.ps1, piece "windows", against
--  what tinystories.py's own PretokDataset yields).  A windows file that
--  tinystories_ref.py train-windows wrote for a folder of shards names
--  them ("shard data26.bin" before that shard's windows), and takes the
--  folder that holds them in place of a shard, here and in eval and
--  train (Llamada.Data.Read_Shards).
--
--    llamada_train eval <checkpoint.bin> <shard.bin> <windows.txt>
--                       [--device=cpu|cuda] [-matmul <form>] [-j <tasks>]
--
--  train.py's estimate_loss on the windows listed (Llamada.Evaluation):
--  "window <k> start <s> loss <loss>" for each, then their mean and its
--  standard error.  The forward passes and the loss run on the GPU
--  where there is one (train.py's device, cuda; a line on standard error
--  says so), on the CPU without one; --device=cpu runs them on the CPU,
--  --device=cuda on the GPU, and without a GPU it stops with a message.
--
--  -matmul says how the GPU's matmuls compute (Llamada.GPU.Precision):
--  tf32x3, the default, on the tensor cores, at about float's accuracy
--  but not its bits; exact, each sum as the CPU adds it, which gives the
--  CPU run's output byte for byte.  A GPU without TF32 tensor cores
--  (compute capability below 8.0) runs them exact, and says so.
--
--    llamada_train train <checkpoint.bin> <shard.bin> <windows.txt>
--                        [<val.bin> <val_windows.txt>]
--                        [--<setting>=<value> ...] [-iters <n>] [-save]
--                        [-dump <dir>] [-matmul <form>] [-j <tasks>]
--    llamada_train train <shard.bin> <windows.txt>
--                        [<val.bin> <val_windows.txt>] --init_from=resume
--                        [--<setting>=<value> ...] [-iters <n>] [-save] ...
--
--  train.py's training loop (Llamada.Trainer), from the checkpoint's
--  weights with AdamW's moments at zero, on the windows listed, in order:
--  iteration K reads windows K * n + 1 .. (K + 1) * n, n being batch_size
--  * gradient_accumulation_steps.  The settings are train.py's, given as
--  its configurator takes them (--learning_rate=5e-5), with its defaults:
--  batch_size, gradient_accumulation_steps, max_iters, learning_rate,
--  weight_decay, beta1, beta2, grad_clip, decay_lr, warmup_iters,
--  eval_interval, eval_iters, eval_only, always_save_checkpoint, out_dir,
--  init_from (resume only: llamada starts from a checkpoint, not from
--  random weights), and device: cpu or cuda (train.py's default, and
--  llamada's where there is a GPU, the CPU without one), which runs the
--  whole step (forward pass, loss, backward pass) on the GPU, its matmuls
--  as -matmul says (the CPU's output only with -matmul exact).  It runs
--  iterations 0 .. max_iters, as train.py does, or the first n with
--  -iters n (0 included).  Each iteration
--  prints train.py's log line (its loss being the last micro-step's batch
--  mean), and its times to standard error.
--  With a validation shard and its windows (tinystories_ref.py windows),
--  it evaluates as train.py does: at each iteration whose number is a
--  multiple of eval_interval, before its step, estimate_loss on
--  eval_iters batches of batch_size windows of each split, from the first
--  window listed (train.py's iterators start again for each evaluation),
--  printing "step <k>: train loss <l>, val loss <l>"; then, when the val
--  loss is below best_val_loss or with always_save_checkpoint, that loss
--  becomes best_val_loss and, after iteration 0, it saves into out_dir as
--  -save does ("saving checkpoint to <out_dir>").  eval_only stops it after
--  iteration 0's evaluation, as in train.py (which reads it only there).
--  Without them it doesn't evaluate (the user's choice; train.py always
--  does), says so, and refuses the four evaluation settings.
--  -save writes, when the run stops, train.py's two checkpoint files into
--  out_dir (train.py's "out" by default): model.bin, the weights in
--  run.c's format, as train.py's model_export writes it, and ckpt.bin,
--  llamada's form of its ckpt.pt (Llamada.Model.Saved_Magic): the
--  iterations done, best_val_loss, the weights and AdamW's moments.
--  (train.py saves only when it evaluates, and so never its last
--  iteration's weights; -save is llamada's, kept as the user chose.)
--  --init_from=resume takes the model, the moments and best_val_loss from
--  out_dir's ckpt.bin instead of a checkpoint, and goes on from the
--  iteration after the last one done, to max_iters, or for n more with
--  -iters n.  It goes on in the windows too, where train.py's reseeded
--  iterator would read them from the first again (the user's choice):
--  iteration K reads windows K * n + 1 .. (K + 1) * n, so a run stopped
--  and resumed computes what one run does, bit for bit.
--  -dump writes, into <dir>, each window's loss and each iteration's
--  exact learning rate and norm, and each evaluation's losses, to
--  standard output, and as float32 files in the checkpoint's order:
--  iter<k>.g_raw.bin, the gradient before clipping, iter<k>.g.bin after,
--  and iter<k>.p.bin, .m.bin and .v.bin, the weights and moments after
--  the step (scripts/check.ps1, piece "training").
--
--  -j sets how many tasks run at once (by default, one per processor);
--  standard output is the same whatever it is.
procedure Llamada_Train is
   use Ada.Command_Line;
   use Ada.Text_IO;
   use type Ada.Real_Time.Time;

   Usage_Error : exception;
   --  A setting train.py wouldn't run with; the message says which.
   Setting_Error : exception;

   procedure Usage is
   begin
      Put_Line
        (Standard_Error,
         "usage: llamada_train pretokenize <checkpoint.bin> <tokenizer.bin>"
         & " <stories> <shard.bin> [-j <tasks>]"
         & ASCII.LF
         & "       llamada_train windows <shard.bin | folder> <windows.txt>"
         & ASCII.LF
         & "       llamada_train eval <checkpoint.bin> <shard.bin>"
         & " <windows.txt> [--device=cpu|cuda] [-matmul <form>]"
         & " [-j <tasks>]"
         & ASCII.LF
         & "       llamada_train train <checkpoint.bin> <shard.bin>"
         & " <windows.txt> [<val.bin> <val_windows.txt>]"
         & ASCII.LF
         & "                           [--<setting>=<value> ...]"
         & " [-iters <n>] [-save] [-dump <dir>]"
         & ASCII.LF
         & "                           [-matmul exact|tf32x3] [-j <tasks>]"
         & ASCII.LF
         & "       llamada_train train <shard.bin> <windows.txt>"
         & " [<val.bin> <val_windows.txt>] --init_from=resume [...]");
      Set_Exit_Status (Failure);
   end Usage;

   function Trim (S : String) return String is
     (Ada.Strings.Fixed.Trim (S, Ada.Strings.Left));

   package String_Vectors is new Ada.Containers.Indefinite_Vectors
     (Positive, String);

   --  The command line: positional arguments, train.py's settings
   --  (--name=value) and llamada's own options.
   Positional : String_Vectors.Vector;
   Setting    : String_Vectors.Vector;
   Workers    : Positive :=
     Positive (System.Multiprocessors.Number_Of_CPUs);
   Dump_Dir   : String_Vectors.Vector;  --  empty, or the one directory
   Iters      : Natural := 0;           --  -iters, if Iters_Set
   Iters_Set  : Boolean := False;
   Save_Set   : Boolean := False;       --  -save given
   Matmul     : Llamada.GPU.Precision := Llamada.GPU.TF32x3;
   Matmul_Set : Boolean := False;       --  -matmul given

   Start : constant Ada.Real_Time.Time := Ada.Real_Time.Clock;

   --  The value of train.py's setting Name, the last --Name= given (as its
   --  configurator takes them, in order), or Default.
   function Setting_Value (Name, Default : String) return String is
      Key : constant String := "--" & Name & "=";
   begin
      for S of reverse Setting loop
         if S'Length >= Key'Length
           and then S (S'First .. S'First + Key'Length - 1) = Key
         then
            return S (S'First + Key'Length .. S'Last);
         end if;
      end loop;
      return Default;
   end Setting_Value;

   --  out_dir/ckpt.bin, which --init_from=resume reads (out_dir: train.py's
   --  default "out").
   function Saved_Checkpoint return String is
     (Ada.Directories.Compose (Setting_Value ("out_dir", "out"), "ckpt.bin"));

   --  train.py's device setting, the last --device= given: "cpu" or
   --  "cuda", or "" without one (Open_GPU's default).
   function Device return String is
      Key : constant String := "--device=";
   begin
      for S of reverse Setting loop
         if S'Length >= Key'Length
           and then S (S'First .. S'First + Key'Length - 1) = Key
         then
            declare
               V : constant String := S (S'First + Key'Length .. S'Last);
            begin
               if V = "cpu" or else V = "cuda" then
                  return V;
               end if;
               raise Setting_Error with S & ": device is cpu or cuda";
            end;
         end if;
      end loop;
      return "";
   end Device;

   --  Opens the GPU for the device asked for (Device), True where the run
   --  goes on it: "cpu", the CPU; "cuda", the GPU, Llamada.CUDA.No_GPU
   --  stopping the run without one; "", train.py's default, the GPU where
   --  there is one (a line on standard error says so), else the CPU.
   function Open_GPU (Asked : String) return Boolean is
   begin
      if Asked = "cpu" then
         return False;
      end if;
      begin
         Llamada.GPU.Open;
      exception
         when Llamada.CUDA.No_GPU =>
            if Asked = "cuda" then
               raise;
            end if;
            return False;
      end;
      if Asked = "" then
         Put_Line
           (Standard_Error,
            "llamada_train: on the GPU (" & Llamada.CUDA.Device_Name & ")");
      end if;
      return True;
   end Open_GPU;

   --  The GPU's matmuls, once it is open: -matmul's form, or by default
   --  3xTF32, or exact on a GPU without TF32 tensor cores.  With
   --  --device=cpu, -matmul can only be exact.
   function GPU_Matmul return Llamada.GPU.Precision is
      use type Llamada.GPU.Precision;
   begin
      if Matmul_Set then
         if Matmul /= Llamada.GPU.Exact
           and then not Llamada.GPU.Has_Tensor_Cores
         then
            raise Setting_Error with
              "-matmul " & Ada.Characters.Handling.To_Lower (Matmul'Image)
              & ": this GPU has no TF32 tensor cores (compute capability "
              & Llamada.CUDA.Compute_Capability & ")";
         end if;
         return Matmul;
      elsif Llamada.GPU.Has_Tensor_Cores then
         return Llamada.GPU.TF32x3;
      else
         Put_Line
           (Standard_Error,
            "llamada_train: this GPU has no TF32 tensor cores (compute"
            & " capability " & Llamada.CUDA.Compute_Capability
            & "): its matmuls are exact");
         return Llamada.GPU.Exact;
      end if;
   end GPU_Matmul;

   procedure Refuse_CPU_Matmul is
      use type Llamada.GPU.Precision;
   begin
      if Matmul_Set and then Matmul /= Llamada.GPU.Exact then
         raise Setting_Error with
           "-matmul " & Ada.Characters.Handling.To_Lower (Matmul'Image)
           & " is for the GPU: the CPU's matmuls are exact (give"
           & " --device=cuda)";
      end if;
   end Refuse_CPU_Matmul;

   function Seconds return Duration is
     (Ada.Real_Time.To_Duration (Ada.Real_Time.Clock - Start));

   procedure Pretokenize
     (Checkpoint, Tokenizer_File, Stories, Shard : String)
   is
      Cfg   : constant Llamada.Model.Config :=
        Llamada.Model.Read_Config (Checkpoint);
      T     : Llamada.Tokenizer.Tokenizer;
      Count : Natural;
      Ids   : Natural;
   begin
      Llamada.Tokenizer.Load (T, Tokenizer_File, Cfg.Vocab_Size);
      Llamada.Data.Pretokenize (T, Stories, Shard, Workers, Count, Ids);
      Put_Line
        (Trim (Count'Image) & " stories, " & Trim (Ids'Image) & " ids");
      Put_Line
        (Standard_Error,
         "pretokenized in" & Duration'Image (Seconds) & " s with"
         & Workers'Image & " tasks");
   end Pretokenize;

   --  llamada_train windows: each window's ids, as training reads them.
   procedure Print_Windows (Shard, Windows : String) is
      Ids         : Llamada.Data.Id_Array_Ref;
      Starts      : Llamada.Data.Start_Array_Ref;
      Shards      : Llamada.Data.Shard_List;
      Offsets     : Llamada.Data.Offset_Array_Ref;
      Max_Seq_Len : Positive;
   begin
      Llamada.Data.Read_Windows (Windows, Max_Seq_Len, Starts, Shards);
      Llamada.Data.Read_Shards
        (Shard, Windows, Max_Seq_Len, Shards, Starts.all, Offsets, Ids);
      for K in Offsets'Range loop
         Put ("window" & K'Image & " ids");
         for P in 0 .. Max_Seq_Len loop
            Put (Ids (Offsets (K) + P)'Image);
         end loop;
         New_Line;
      end loop;
   end Print_Windows;

   procedure Eval (Checkpoint, Shard, Windows : String) is
      Cfg : constant Llamada.Model.Config :=
        Llamada.Model.Read_Config (Checkpoint);

      package Shape is new Llamada.Shapes (Cfg);
      package Engine is new Llamada.Engine (Shape);
      package Train is new Llamada.Training (Engine);
      package Eval is new Llamada.Evaluation (Train);

      package Real_IO is new Ada.Text_IO.Float_IO (Llamada.Real);
      package Long_IO is new Ada.Text_IO.Float_IO (Long_Float);

      W           : Engine.Weights;
      Ids         : Llamada.Data.Id_Array_Ref;
      Starts      : Llamada.Data.Start_Array_Ref;
      Shards      : Llamada.Data.Shard_List;
      Offsets     : Llamada.Data.Offset_Array_Ref;
      Max_Seq_Len : Positive;
      Device_W    : aliased Train.Device_Weights;
      On          : access constant Train.Device_Weights := null;
   begin
      for S of Setting loop
         if Ada.Strings.Fixed.Index (S, "--device=") /= S'First then
            raise Setting_Error with S & ": eval takes only --device";
         end if;
      end loop;
      Llamada.Data.Read_Windows (Windows, Max_Seq_Len, Starts, Shards);
      if Max_Seq_Len /= Cfg.Seq_Len then
         raise Llamada.Data.Format_Error with
           Windows & ": windows of" & Max_Seq_Len'Image
           & " positions, but the model's context is" & Cfg.Seq_Len'Image;
      end if;
      if Starts'Length = 0 then
         raise Llamada.Data.Format_Error with Windows & ": no windows";
      end if;
      Llamada.Data.Read_Shards
        (Shard, Windows, Cfg.Seq_Len, Shards, Starts.all, Offsets, Ids);
      Engine.Load (Checkpoint, W);
      if Open_GPU (Device) then
         Train.Upload (W, Device_W, GPU_Matmul);
         On := Device_W'Access;
      else
         Refuse_CPU_Matmul;
      end if;

      declare
         Losses : Eval.Loss_Array (Starts'Range);
         N      : constant Long_Float := Long_Float (Losses'Length);
         Sum    : Long_Float := 0.0;
         Mean   : Long_Float;
         Square : Long_Float := 0.0;
         Error  : Long_Float := 0.0;
      begin
         Eval.Window_Losses
           (W, Ids.all, Offsets.all, Workers, Losses, On);
         for K in Losses'Range loop
            Put ("window " & Trim (K'Image) & " start "
                 & Trim (Starts (K)'Image) & " loss ");
            Real_IO.Put (Losses (K), Fore => 1, Aft => 8, Exp => 3);
            New_Line;
            Sum := Sum + Long_Float (Losses (K));
         end loop;
         Mean := Sum / N;
         if Losses'Length > 1 then
            for L of Losses loop
               Square := Square + (Long_Float (L) - Mean) ** 2;
            end loop;
            Error := Llamada.Math.Long_Sqrt (Square / (N - 1.0) / N);
         end if;
         Put ("mean ");
         Long_IO.Put (Mean, Fore => 1, Aft => 8, Exp => 3);
         Put (" windows " & Trim (Losses'Length'Image) & " standard error ");
         Long_IO.Put (Error, Fore => 1, Aft => 2, Exp => 3);
         New_Line;
         Put_Line
           (Standard_Error,
            "evaluated" & Losses'Length'Image & " windows in"
            & Duration'Image (Seconds) & " s with"
            & Positive'Image (Positive'Min (Workers, Losses'Length))
            & " tasks");
      end;
   end Eval;

   function Bits is new Ada.Unchecked_Conversion
     (Long_Float, Interfaces.Unsigned_64);

   --  A double's bits as 16 hex digits, for the checks to read exactly.
   function Hex (X : Long_Float) return String is
      use type Interfaces.Unsigned_64;
      Hex_Digits : constant String := "0123456789ABCDEF";
      B          : Interfaces.Unsigned_64 := Bits (X);
      R          : String (1 .. 16);
   begin
      for I in reverse R'Range loop
         R (I) := Hex_Digits (Natural (B mod 16) + 1);
         B := B / 16;
      end loop;
      return R;
   end Hex;

   --  From: a checkpoint, or with Resume, a saved one (ckpt.bin).
   --  Val_Shard and Val_Windows: the validation split, or "" for none.
   procedure Train_Loop
     (From, Shard, Windows, Val_Shard, Val_Windows : String;
      Resume                                      : Boolean)
   is
      use type Llamada.Real;

      Evaluating : constant Boolean := Val_Shard /= "";

      Cfg : constant Llamada.Model.Config :=
        (if Resume then Llamada.Model.Read_Saved_Config (From)
         else Llamada.Model.Read_Config (From));

      package Shape is new Llamada.Shapes (Cfg);
      package Engine is new Llamada.Engine (Shape);
      package Tr is new Llamada.Training (Engine);
      package Loop_Of is new Llamada.Trainer (Tr);

      package Real_IO is new Ada.Text_IO.Float_IO (Llamada.Real);
      package Long_IO is new Ada.Text_IO.Float_IO (Long_Float);

      Set     : Loop_Of.Settings;
      Use_GPU : Boolean := False;  --  Open_GPU's answer

      --  One --name=value of the command line into Set.
      procedure Apply (S : String) is
         Eq : constant Natural := Ada.Strings.Fixed.Index (S, "=");
      begin
         if Eq = 0 then
            raise Setting_Error with S & ": not --<setting>=<value>";
         end if;
         declare
            Name  : constant String := S (S'First + 2 .. Eq - 1);
            Value : constant String := S (Eq + 1 .. S'Last);
         begin
            if Name = "batch_size" then
               Set.Batch_Size := Positive'Value (Value);
            elsif Name = "gradient_accumulation_steps" then
               Set.Gradient_Accumulation_Steps := Positive'Value (Value);
            elsif Name = "max_iters" then
               Set.Max_Iters := Natural'Value (Value);
            elsif Name = "warmup_iters" then
               Set.Warmup_Iters := Natural'Value (Value);
            elsif Name = "learning_rate" then
               Set.Learning_Rate := Long_Float'Value (Value);
            elsif Name = "weight_decay" then
               Set.Weight_Decay := Long_Float'Value (Value);
            elsif Name = "beta1" then
               Set.Beta1 := Long_Float'Value (Value);
            elsif Name = "beta2" then
               Set.Beta2 := Long_Float'Value (Value);
            elsif Name = "grad_clip" then
               Set.Grad_Clip := Long_Float'Value (Value);
            elsif Name = "decay_lr" and then Value = "True" then
               Set.Decay_LR := True;
            elsif Name = "decay_lr" and then Value = "False" then
               Set.Decay_LR := False;
            elsif Name = "decay_lr" then
               raise Setting_Error with S & ": decay_lr is True or False";
            elsif (Name = "eval_interval" or else Name = "eval_iters"
                   or else Name = "eval_only"
                   or else Name = "always_save_checkpoint")
              and then not Evaluating
            then
               raise Setting_Error with
                 S & ": evaluating needs the validation shard and its"
                 & " windows (<val.bin> <val_windows.txt> after"
                 & " <windows.txt>)";
            elsif Name = "eval_interval" then
               Set.Eval_Interval := Positive'Value (Value);
            elsif Name = "eval_iters" then
               Set.Eval_Iters := Positive'Value (Value);
            elsif Name = "eval_only" and then Value = "True" then
               Set.Eval_Only := True;
            elsif Name = "eval_only" and then Value = "False" then
               Set.Eval_Only := False;
            elsif Name = "eval_only" then
               raise Setting_Error with S & ": eval_only is True or False";
            elsif Name = "always_save_checkpoint" and then Value = "True"
            then
               Set.Always_Save_Checkpoint := True;
            elsif Name = "always_save_checkpoint" and then Value = "False"
            then
               Set.Always_Save_Checkpoint := False;
            elsif Name = "always_save_checkpoint" then
               raise Setting_Error with
                 S & ": always_save_checkpoint is True or False";
            elsif Name = "device"
              and then (Value = "cpu" or else Value = "cuda")
            then
               null;  --  Device's, for Open_GPU
            elsif Name = "device" then
               raise Setting_Error with S & ": device is cpu or cuda";
            elsif Name = "out_dir" then
               null;  --  Setting_Value's, for -save and resuming
            elsif Name = "init_from" and then Value = "resume" then
               null;  --  the command line's form, and From, say so
            elsif Name = "init_from" then
               raise Setting_Error with
                 S & ": init_from is resume (llamada starts from a"
                 & " checkpoint, not from random weights)";
            else
               raise Setting_Error with
                 S & ": not one of train.py's settings that llamada_train"
                 & " takes";
            end if;
         exception
            when Constraint_Error =>
               raise Setting_Error with S & ": not a value for " & Name;
         end;
      end Apply;

      --  A number as Python's format () writes it: "{:.4f}", "{:e}".
      function Fixed_4 (X : Long_Float) return String is
         Buffer : String (1 .. 40);
      begin
         Long_IO.Put (Buffer, X, Aft => 4, Exp => 0);
         return Trim (Buffer);
      end Fixed_4;

      function Scientific (X : Long_Float) return String is
         Buffer : String (1 .. 40);
      begin
         Long_IO.Put (Buffer, X, Aft => 6, Exp => 3);
         for C of Buffer loop
            if C = 'E' then
               C := 'e';
            end if;
         end loop;
         return Trim (Buffer);
      end Scientific;

      W, G        : Engine.Weights;
      Rope        : Llamada.Vector_Access;
      Device_W    : aliased Tr.Device_Weights;
      On          : access constant Tr.Device_Weights := null;
      State       : Tr.Optimizer_State;
      Space       : Loop_Of.Workspace_Ref;
      Ids         : Llamada.Data.Id_Array_Ref;
      Starts      : Llamada.Data.Start_Array_Ref;
      Val_Ids     : Llamada.Data.Id_Array_Ref;
      Val_Starts  : Llamada.Data.Start_Array_Ref;
      Shards      : Llamada.Data.Shard_List;
      Val_Shards  : Llamada.Data.Shard_List;
      --  Where the windows start in Ids and Val_Ids (Read_Shards); Starts
      --  and Val_Starts are where they start in their shards.
      Offsets     : Llamada.Data.Offset_Array_Ref;
      Val_Offsets : Llamada.Data.Offset_Array_Ref;
      Max_Seq_Len : Positive;
      --  train.py's best_val_loss.
      Best        : Llamada.Real := Llamada.Model.First_Best_Val_Loss;

      --  Refuse a windows file that holds fewer windows than an evaluation
      --  reads from it.
      procedure Need_Evaluated (File : String; Has : Natural) is
         Reads : constant Long_Long_Integer :=
           Long_Long_Integer (Set.Eval_Iters)
           * Long_Long_Integer (Set.Batch_Size);
      begin
         if Long_Long_Integer (Has) < Reads then
            raise Setting_Error with
              File & ":" & Has'Image & " windows, but an evaluation reads"
              & " the first" & Reads'Image & " (eval_iters * batch_size)";
         end if;
      end Need_Evaluated;
   begin
      for S of Setting loop
         Apply (S);
      end loop;
      if Set.Grad_Clip < 0.0 then
         raise Setting_Error with "grad_clip is 0 (no clipping) or more";
      end if;
      if Set.Decay_LR and then Set.Max_Iters <= Set.Warmup_Iters then
         raise Setting_Error with
           "with decay_lr, max_iters must be more than warmup_iters:"
           & " train.py's get_lr divides by their difference";
      end if;
      Llamada.Data.Read_Windows (Windows, Max_Seq_Len, Starts, Shards);
      if Max_Seq_Len /= Cfg.Seq_Len then
         raise Llamada.Data.Format_Error with
           Windows & ": windows of" & Max_Seq_Len'Image
           & " positions, but the model's context is" & Cfg.Seq_Len'Image;
      end if;
      if Evaluating then
         Need_Evaluated (Windows, Starts'Length);
         Llamada.Data.Read_Windows
           (Val_Windows, Max_Seq_Len, Val_Starts, Val_Shards);
         if Max_Seq_Len /= Cfg.Seq_Len then
            raise Llamada.Data.Format_Error with
              Val_Windows & ": windows of" & Max_Seq_Len'Image
              & " positions, but the model's context is"
              & Cfg.Seq_Len'Image;
         end if;
         Need_Evaluated (Val_Windows, Val_Starts'Length);
      end if;
      if Resume then
         Loop_Of.Load_Saved (From, W, State, Rope, Best);
         Put_Line
           (Standard_Error,
            "resuming from " & From & " after" & State.Step'Image
            & " iterations");
      else
         Engine.Load (From, W, Rope);
         Tr.Allocate (W, State);
      end if;

      declare
         --  The iterations done (AdamW's steps), the first one to run.
         Done    : constant Natural := State.Step;
         Per     : constant Positive := Loop_Of.Windows_Per_Iteration (Set);
         --  train.py stops once iter_num passes max_iters, after a step:
         --  from 0, max_iters + 1 iterations, and at least one.
         Runs    : constant Natural :=
           (if Iters_Set then Iters
            else Natural'Max (1, Set.Max_Iters + 1 - Done));
         --  eval_only stops at iteration 0, before its step.
         Steps   : constant Natural :=
           (if Evaluating and then Set.Eval_Only and then Done = 0 then 0
            else Runs);
         Tasks   : constant Positive := Positive'Min (Workers, Per);
         --  Every position of every window of an iteration: the loss's
         --  mean over a micro-step's batch, divided by
         --  gradient_accumulation_steps.
         Count   : constant Positive := Per * Cfg.Seq_Len;
         Dumping : constant Boolean := not Dump_Dir.Is_Empty;
      begin
         if Steps > 0 and then Starts'Length < (Done + Steps) * Per then
            raise Setting_Error with
              Windows & ":" & Starts'Length'Image & " windows, but"
              & " iterations" & Done'Image & " to"
              & Natural'Image (Done + Steps - 1) & ", of" & Per'Image
              & " each, read" & Positive'Image ((Done + Steps) * Per);
         end if;
         Llamada.Data.Read_Shards
           (Shard, Windows, Cfg.Seq_Len, Shards, Starts.all, Offsets, Ids);
         if Evaluating then
            Llamada.Data.Read_Shards
              (Val_Shard, Val_Windows, Cfg.Seq_Len, Val_Shards,
               Val_Starts.all, Val_Offsets, Val_Ids);
         end if;
         Tr.Allocate_Gradients (W, G);
         Use_GPU := Open_GPU (Device);
         if Use_GPU then
            Tr.Upload (W, Device_W, GPU_Matmul);
            On := Device_W'Access;
         else
            Refuse_CPU_Matmul;
         end if;
         Loop_Of.Allocate (W, Tasks, Space, On_GPU => Use_GPU);
         if not Evaluating then
            Put_Line
              (Standard_Error,
               "llamada_train: not evaluating: no validation shard and"
               & " windows given");
         end if;

         for It in Done .. Done + Runs - 1 loop
            --  train.py's evaluation, before the iteration's step.
            if Evaluating and then It mod Set.Eval_Interval = 0 then
               declare
                  Began : constant Duration := Seconds;
                  Train : Llamada.Real;
                  Val   : Llamada.Real;
                  Dir   : constant String := Setting_Value ("out_dir", "out");
               begin
                  Loop_Of.Estimate_Loss
                    (Set, W, Ids.all, Offsets.all, Space.all, Tasks, Train,
                     On);
                  Loop_Of.Estimate_Loss
                    (Set, W, Val_Ids.all, Val_Offsets.all, Space.all,
                     Tasks, Val, On);
                  Put_Line ("step " & Trim (It'Image) & ": train loss "
                            & Fixed_4 (Long_Float (Train)) & ", val loss "
                            & Fixed_4 (Long_Float (Val)));
                  if Dumping then
                     Put_Line ("iter " & Trim (It'Image) & " eval train "
                               & Hex (Long_Float (Train)) & " val "
                               & Hex (Long_Float (Val)));
                  end if;
                  Put_Line
                    (Standard_Error,
                     "step" & It'Image & ": evaluated"
                     & Positive'Image (2 * Set.Eval_Iters * Set.Batch_Size)
                     & " windows in" & Duration'Image (Seconds - Began)
                     & " s");
                  if Val < Best or else Set.Always_Save_Checkpoint then
                     Best := Val;
                     if It > 0 then
                        Put_Line ("saving checkpoint to " & Dir);
                        Loop_Of.Save (Dir, W, State, Rope, Best);
                     end if;
                  end if;
               end;
            end if;
            exit when It = 0 and then Evaluating and then Set.Eval_Only;
            declare
               First   : constant Positive := Starts'First + It * Per;
               Batch   : Llamada.Data.Offset_Array renames
                 Offsets (First .. First + Per - 1);
               Name    : constant String :=
                 (if Dumping then Dump_Dir (1) & "/iter" & Trim (It'Image)
                  else "");
               Losses  : Loop_Of.Loss_Array (Batch'Range);
               Spent   : Loop_Of.Times;
               Norm    : Long_Float;
               Clipped : Boolean;
               LR      : Long_Float;
               Began   : constant Duration := Seconds;
               Last    : Long_Float := 0.0;
            begin
               Loop_Of.Batch_Gradient
                 (W, Ids.all, Batch, Count, Space.all, Tasks, G, Losses,
                  Spent, On);
               if Dumping then
                  for K in Batch'Range loop
                     Put ("iter " & Trim (It'Image) & " window "
                          & Trim (K'Image) & " start "
                          & Trim (Starts (K)'Image) & " loss ");
                     Real_IO.Put (Losses (K), Fore => 1, Aft => 8, Exp => 3);
                     New_Line;
                  end loop;
                  Engine.Write_Tensors (Name & ".g_raw.bin", G);
               end if;
               Loop_Of.Clip (Set, G, Norm, Clipped);
               if Dumping then
                  Engine.Write_Tensors (Name & ".g.bin", G);
               end if;
               LR := Loop_Of.Learning_Rate (Set, It);
               Loop_Of.Step (Set, W, G, State, LR);
               if Use_GPU then
                  Tr.Refresh (W, Device_W);  --  the next forward pass's
               end if;
               if Dumping then
                  Engine.Write_Tensors (Name & ".p.bin", W);
                  Engine.Write_Tensors (Name & ".m.bin", State.M);
                  Engine.Write_Tensors (Name & ".v.bin", State.V);
                  Put_Line ("iter " & Trim (It'Image) & " lr " & Hex (LR)
                            & " norm " & Hex (Norm) & " clipped "
                            & (if Clipped then "1" else "0"));
               end if;

               --  train.py's log line, its loss the last micro-step's
               --  batch mean (loss.item () * gradient_accumulation_steps).
               for K in Batch'Last - Set.Batch_Size + 1 .. Batch'Last loop
                  Last := Last + Long_Float (Losses (K));
               end loop;
               Last := Last / Long_Float (Set.Batch_Size);
               Put_Line (Trim (It'Image) & " | loss " & Fixed_4 (Last)
                         & " | lr " & Scientific (LR) & " | norm "
                         & Fixed_4 (Norm));
               Put_Line
                 (Standard_Error,
                  "iter" & It'Image & ":" & Per'Image & " windows in"
                  & Duration'Image (Seconds - Began) & " s with" & Tasks'Image
                  & " tasks; per window, forward"
                  & Duration'Image (Spent.Forward / Per) & " s, backward"
                  & Duration'Image (Spent.Backward / Per) & " s");
            end;
         end loop;
         if Save_Set then
            declare
               Dir : constant String := Setting_Value ("out_dir", "out");
            begin
               Loop_Of.Save (Dir, W, State, Rope, Best);
               Put_Line
                 (Standard_Error,
                  "saved model.bin and ckpt.bin in " & Dir & " after"
                  & State.Step'Image & " iterations");
            end;
         else
            Put_Line
              (Standard_Error,
               "llamada_train: the weights after" & State.Step'Image
               & " iterations are not saved (-save saves them)");
         end if;
      end;
   end Train_Loop;

begin
   declare
      I : Positive := 1;
   begin
      while I <= Argument_Count loop
         declare
            A : constant String := Argument (I);
         begin
            if A = "-save" then
               Save_Set := True;
               I := I + 1;
            elsif A = "-j" or else A = "-dump" or else A = "-iters"
              or else A = "-matmul"
            then
               if I = Argument_Count then
                  raise Usage_Error;
               end if;
               declare
                  V : constant String := Argument (I + 1);
               begin
                  if A = "-j" then
                     Workers := Positive'Value (V);
                  elsif A = "-dump" then
                     Dump_Dir.Append (V);
                  elsif A = "-matmul" then
                     Matmul := Llamada.GPU.Precision'Value (V);
                     Matmul_Set := True;
                  else
                     Iters := Natural'Value (V);
                     Iters_Set := True;
                  end if;
               exception
                  when Constraint_Error =>
                     raise Usage_Error;
               end;
               I := I + 2;
            elsif A'Length > 2 and then A (A'First .. A'First + 1) = "--" then
               Setting.Append (A);
               I := I + 1;
            else
               Positional.Append (A);
               I := I + 1;
            end if;
         end;
      end loop;
   end;

   if Positional.Is_Empty or else Natural (Dump_Dir.Length) > 1 then
      raise Usage_Error;
   elsif (Positional (1) = "pretokenize" or else Positional (1) = "windows")
     and then Matmul_Set
   then
      raise Usage_Error;
   elsif Positional (1) /= "train"
     and then (Iters_Set or else Save_Set or else not Dump_Dir.Is_Empty
               or else (Positional (1) /= "eval"
                        and then not Setting.Is_Empty))
   then
      raise Usage_Error;
   elsif Natural (Positional.Length) = 5
     and then Positional (1) = "pretokenize"
   then
      Pretokenize
        (Positional (2), Positional (3), Positional (4), Positional (5));
   elsif Natural (Positional.Length) = 3 and then Positional (1) = "windows"
   then
      Print_Windows (Positional (2), Positional (3));
   elsif Natural (Positional.Length) = 4 and then Positional (1) = "eval" then
      Eval (Positional (2), Positional (3), Positional (4));
   elsif Positional (1) = "train"
     and then Setting_Value ("init_from", "") = "resume"
   then
      --  train.py's resume takes the model from out_dir, not from a file
      --  of the command line's.
      case Natural (Positional.Length) is
         when 3 =>
            Train_Loop
              (Saved_Checkpoint, Positional (2), Positional (3), "", "",
               Resume => True);
         when 5 =>
            Train_Loop
              (Saved_Checkpoint, Positional (2), Positional (3),
               Positional (4), Positional (5), Resume => True);
         when 4 | 6 =>
            raise Setting_Error with
              "--init_from=resume takes the model from "
              & Saved_Checkpoint & ": give no checkpoint";
         when others =>
            raise Usage_Error;
      end case;
   elsif Natural (Positional.Length) = 4 and then Positional (1) = "train" then
      Train_Loop
        (Positional (2), Positional (3), Positional (4), "", "",
         Resume => False);
   elsif Natural (Positional.Length) = 6 and then Positional (1) = "train" then
      Train_Loop
        (Positional (2), Positional (3), Positional (4), Positional (5),
         Positional (6), Resume => False);
   else
      raise Usage_Error;
   end if;
exception
   when Usage_Error =>
      Usage;
   when E : Llamada.CUDA.No_GPU =>
      Put_Line
        (Standard_Error,
         "llamada_train: no GPU: " & Ada.Exceptions.Exception_Message (E));
      Set_Exit_Status (Failure);
   when E : Setting_Error
          | Llamada.CUDA.CUDA_Error
          | Llamada.Model.Format_Error
          | Llamada.Tokenizer.Format_Error
          | Llamada.Data.Format_Error
          | Ada.IO_Exceptions.Name_Error
          | Ada.IO_Exceptions.Use_Error
          | Ada.IO_Exceptions.Device_Error =>
      Put_Line
        (Standard_Error,
         "llamada_train: " & Ada.Exceptions.Exception_Message (E));
      Set_Exit_Status (Failure);
end Llamada_Train;
