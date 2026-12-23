with Ada.Command_Line;
with Ada.Exceptions;
with Ada.IO_Exceptions;
with Ada.Real_Time;
with Ada.Text_IO;

with Llamada.CUDA;
with Llamada.Diagnostics;
with Llamada.GPU;
with Llamada.Model;
with Llamada.Tokenizer;

--  Bit-exact dumps for checking each piece of the port against run.c.
--  Same subcommands and output format as tools/ref_dump.c; run both
--  through scripts/check.ps1.  "info" is a readable summary, not checked.
procedure Llamada_Dump is
   use Ada.Command_Line;
   use Ada.Text_IO;
   use type Ada.Real_Time.Time;

   --  One literal per piece; 'Value parses the subcommand (any case).
   type Command is
     (Info, Weights, Math, Kernels, GPU, GPU_Backward, GPU_Exp, GPU_Step,
      TF32,
      Forward, GPU_Forward, Sequence, GPU_Sequence,
      Loss, Backward, Gradients, GPU_Gradients, TF32x3_Gradients, Optimizer,
      Generate, Sample,
      Decode, Encode);

   --  The exit status of "gpu" where there is no GPU, which
   --  scripts/check.ps1 reports as skipped rather than failed.
   No_GPU_Status : constant Exit_Status := 3;

   procedure Usage is
   begin
      Put_Line
        (Standard_Error,
         "usage: llamada_dump"
         & " <info|weights|math|kernels|gpu|gpu_backward|gpu_exp|gpu_step"
         & "|tf32"
         & "|forward|gpu_forward"
         & "|sequence"
         & "|gpu_sequence"
         & "|backward|generate"
         & "|sample|decode|encode>"
         & " <checkpoint.bin> [tokenizer.bin]"
         & ASCII.LF
         & "       llamada_dump loss <checkpoint.bin> <sequences.txt>"
         & ASCII.LF
         & "       llamada_dump <gradients|gpu_gradients|tf32x3_gradients>"
         & " <checkpoint.bin>"
         & " <sequences.txt> <output prefix>"
         & ASCII.LF
         & "       llamada_dump optimizer <checkpoint.bin> <sequences.txt>"
         & " <output directory>");
      Set_Exit_Status (Failure);
   end Usage;

   --  run.c's default tokenizer path, unless one is given.
   function Tokenizer_Path return String is
     (if Argument_Count = 3 then Argument (3) else "tokenizer.bin");

   Which : Command;
   CP    : Llamada.Model.Checkpoint;
   Start : Ada.Real_Time.Time;
begin
   if Argument_Count not in 2 .. 4 then
      Usage;
      return;
   end if;

   begin
      Which := Command'Value (Argument (1));
   exception
      when Constraint_Error =>
         Usage;
         return;
   end;

   Start := Ada.Real_Time.Clock;
   Llamada.Model.Load (Argument (2), CP);

   case Which is
      when Info     =>
         Llamada.Diagnostics.Print_Summary
           (Argument (2), CP,
            Ada.Real_Time.To_Duration (Ada.Real_Time.Clock - Start));
      when Weights  => Llamada.Diagnostics.Dump_Weights (Argument (2), CP);
      when Math     => Llamada.Diagnostics.Dump_Math (CP);
      when Kernels  => Llamada.Diagnostics.Dump_Kernels (CP);
      when GPU      => Llamada.Diagnostics.Dump_GPU (CP);
      when GPU_Backward => Llamada.Diagnostics.Dump_GPU_Backward (CP);
      when GPU_Exp  => Llamada.Diagnostics.Dump_GPU_Exp;
      when GPU_Step => Llamada.Diagnostics.Dump_GPU_Step (CP);
      when TF32     => Llamada.Diagnostics.Dump_TF32 (CP);
      when Forward  => Llamada.Diagnostics.Dump_Forward (Argument (2), CP.Cfg);
      when GPU_Forward =>
         Llamada.Diagnostics.Dump_Forward
           (Argument (2), CP.Cfg, On_GPU => True);
      when Sequence =>
         Llamada.Diagnostics.Dump_Sequence (Argument (2), CP.Cfg);
      when GPU_Sequence =>
         Llamada.Diagnostics.Dump_Sequence
           (Argument (2), CP.Cfg, On_GPU => True);
      when Backward =>
         Llamada.Diagnostics.Dump_Backward (Argument (2), CP.Cfg);
      when Loss     =>
         if Argument_Count = 3 then
            Llamada.Diagnostics.Dump_Loss
              (Argument (2), CP.Cfg, Argument (3));
         else
            Usage;
         end if;
      when Gradients | GPU_Gradients | TF32x3_Gradients =>
         if Argument_Count = 4 then
            Llamada.Diagnostics.Dump_Gradients
              (Argument (2), CP.Cfg, Argument (3), Argument (4),
               On_GPU => Which /= Gradients,
               How    =>
                 (if Which = TF32x3_Gradients then Llamada.GPU.TF32x3
                  else Llamada.GPU.Exact));
         else
            Usage;
         end if;
      when Optimizer =>
         if Argument_Count = 4 then
            Llamada.Diagnostics.Dump_Optimizer
              (Argument (2), CP.Cfg, Argument (3), Argument (4));
         else
            Usage;
         end if;
      when Generate =>
         Llamada.Diagnostics.Dump_Generate (Argument (2), CP.Cfg);
      when Sample   => Llamada.Diagnostics.Dump_Sample (CP);
      when Decode   => Llamada.Diagnostics.Dump_Decode (CP, Tokenizer_Path);
      when Encode   => Llamada.Diagnostics.Dump_Encode (CP, Tokenizer_Path);
   end case;
exception
   when E : Llamada.Model.Format_Error
          | Llamada.Tokenizer.Format_Error
          | Ada.IO_Exceptions.Name_Error =>
      Put_Line
        (Standard_Error,
         "llamada_dump: " & Ada.Exceptions.Exception_Message (E));
      Set_Exit_Status (Failure);
   when E : Llamada.CUDA.No_GPU =>
      Put_Line
        (Standard_Error,
         "llamada_dump: no GPU: " & Ada.Exceptions.Exception_Message (E));
      Set_Exit_Status (No_GPU_Status);
   when E : Llamada.CUDA.CUDA_Error =>
      Put_Line
        (Standard_Error,
         "llamada_dump: " & Ada.Exceptions.Exception_Message (E));
      Set_Exit_Status (Failure);
end Llamada_Dump;
