with Ada.Command_Line;
with Ada.Exceptions;
with Ada.IO_Exceptions;
with Ada.Real_Time;
with Ada.Text_IO;

with Llamada.Diagnostics;
with Llamada.Model;

--  For now: load a checkpoint and describe it.  The run.c-style interface
--  (-t, -s, -n, -i) arrives with generation in milestone 3.  Bit-exact
--  dumps for checking against run.c live in llamada_dump.
procedure Llamada_Main is
   use Ada.Command_Line;
   use Ada.Text_IO;
   use type Ada.Real_Time.Time;

   CP    : Llamada.Model.Checkpoint;
   Start : Ada.Real_Time.Time;
begin
   if Argument_Count /= 1 then
      Put_Line (Standard_Error, "usage: llamada <checkpoint.bin>");
      Set_Exit_Status (Failure);
      return;
   end if;

   Start := Ada.Real_Time.Clock;
   Llamada.Model.Load (Argument (1), CP);

   Llamada.Diagnostics.Print_Summary
     (Path         => Argument (1),
      CP           => CP,
      Load_Seconds =>
        Ada.Real_Time.To_Duration (Ada.Real_Time.Clock - Start));
exception
   when E : Llamada.Model.Format_Error | Ada.IO_Exceptions.Name_Error =>
      Put_Line
        (Standard_Error, "llamada: " & Ada.Exceptions.Exception_Message (E));
      Set_Exit_Status (Failure);
end Llamada_Main;
