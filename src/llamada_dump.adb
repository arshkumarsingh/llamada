with Ada.Command_Line;
with Ada.Exceptions;
with Ada.IO_Exceptions;
with Ada.Real_Time;
with Ada.Text_IO;

with Llamada.Diagnostics;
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
   type Command is (Info, Weights, Math, Kernels, Forward, Generate, Decode);

   procedure Usage is
   begin
      Put_Line
        (Standard_Error,
         "usage: llamada_dump"
         & " <info|weights|math|kernels|forward|generate|decode>"
         & " <checkpoint.bin> [tokenizer.bin]");
      Set_Exit_Status (Failure);
   end Usage;

   Which : Command;
   CP    : Llamada.Model.Checkpoint;
   Start : Ada.Real_Time.Time;
begin
   if Argument_Count not in 2 .. 3 then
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
      when Weights  => Llamada.Diagnostics.Dump_Weights (CP);
      when Math     => Llamada.Diagnostics.Dump_Math (CP);
      when Kernels  => Llamada.Diagnostics.Dump_Kernels (CP);
      when Forward  => Llamada.Diagnostics.Dump_Forward (CP);
      when Generate => Llamada.Diagnostics.Dump_Generate (CP);
      when Decode   =>
         --  run.c's default tokenizer path, unless one is given.
         Llamada.Diagnostics.Dump_Decode
           (CP,
            (if Argument_Count = 3 then Argument (3) else "tokenizer.bin"));
   end case;
exception
   when E : Llamada.Model.Format_Error
          | Llamada.Tokenizer.Format_Error
          | Ada.IO_Exceptions.Name_Error =>
      Put_Line
        (Standard_Error,
         "llamada_dump: " & Ada.Exceptions.Exception_Message (E));
      Set_Exit_Status (Failure);
end Llamada_Dump;
