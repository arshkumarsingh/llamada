with Ada.Command_Line;
with Ada.Exceptions;
with Ada.IO_Exceptions;
with Ada.Real_Time;
with Ada.Text_IO;

with Llamada.Diagnostics;
with Llamada.Model;

--  Milestone 1 driver: load a checkpoint and describe it.  The run.c-style
--  interface (-t, -s, -n, -i) arrives with generation in milestone 3.
procedure Llamada_Main is
   use Ada.Command_Line;
   use Ada.Text_IO;
   use type Ada.Real_Time.Time;

   Dump_Flag : constant String := "--dump-weights";

   CP    : Llamada.Model.Checkpoint;
   Start : Ada.Real_Time.Time;
begin
   if Argument_Count not in 1 .. 2
     or else (Argument_Count = 2 and then Argument (2) /= Dump_Flag)
   then
      Put_Line
        (Standard_Error,
         "usage: llamada <checkpoint.bin> [" & Dump_Flag & "]");
      Set_Exit_Status (Failure);
      return;
   end if;

   Start := Ada.Real_Time.Clock;
   Llamada.Model.Load (Argument (1), CP);

   if Argument_Count = 2 then
      Llamada.Diagnostics.Dump_Weights (CP);
   else
      Llamada.Diagnostics.Print_Summary
        (Path         => Argument (1),
         CP           => CP,
         Load_Seconds =>
           Ada.Real_Time.To_Duration (Ada.Real_Time.Clock - Start));
   end if;
exception
   when E : Llamada.Model.Format_Error | Ada.IO_Exceptions.Name_Error =>
      Put_Line
        (Standard_Error, "llamada: " & Ada.Exceptions.Exception_Message (E));
      Set_Exit_Status (Failure);
end Llamada_Main;
