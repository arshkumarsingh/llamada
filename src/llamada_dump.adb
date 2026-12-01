with Ada.Command_Line;
with Ada.Exceptions;
with Ada.IO_Exceptions;
with Ada.Text_IO;

with Llamada.Diagnostics;
with Llamada.Model;

--  Bit-exact dumps for checking each piece of the port against run.c.
--  Same subcommands and output format as tools/ref_dump.c; run both
--  through scripts/check.ps1.
procedure Llamada_Dump is
   use Ada.Command_Line;
   use Ada.Text_IO;

   --  One literal per piece; 'Value parses the subcommand (any case).
   type Piece is (Weights, Math, Kernels, Forward, Generate);

   procedure Usage is
   begin
      Put_Line
        (Standard_Error,
         "usage: llamada_dump <weights|math|kernels|forward|generate>"
         & " <checkpoint.bin>");
      Set_Exit_Status (Failure);
   end Usage;

   Which : Piece;
   CP    : Llamada.Model.Checkpoint;
begin
   if Argument_Count /= 2 then
      Usage;
      return;
   end if;

   begin
      Which := Piece'Value (Argument (1));
   exception
      when Constraint_Error =>
         Usage;
         return;
   end;

   Llamada.Model.Load (Argument (2), CP);

   case Which is
      when Weights => Llamada.Diagnostics.Dump_Weights (CP);
      when Math    => Llamada.Diagnostics.Dump_Math (CP);
      when Kernels => Llamada.Diagnostics.Dump_Kernels (CP);
      when Forward  => Llamada.Diagnostics.Dump_Forward (CP);
      when Generate => Llamada.Diagnostics.Dump_Generate (CP);
   end case;
exception
   when E : Llamada.Model.Format_Error | Ada.IO_Exceptions.Name_Error =>
      Put_Line
        (Standard_Error,
         "llamada_dump: " & Ada.Exceptions.Exception_Message (E));
      Set_Exit_Status (Failure);
end Llamada_Dump;
