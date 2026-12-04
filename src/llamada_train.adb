with Ada.Command_Line;
with Ada.Exceptions;
with Ada.IO_Exceptions;
with Ada.Real_Time;
with Ada.Strings.Fixed;
with Ada.Text_IO;
with System.Multiprocessors;

with Llamada.Data;
with Llamada.Engine;
with Llamada.Evaluation;
with Llamada.Math;
with Llamada.Model;
with Llamada.Shapes;
with Llamada.Tokenizer;
with Llamada.Training;

--  llama2.c's training scripts on llamada's engine, so far their data and
--  evaluation (README: Training data):
--
--    llamada_train pretokenize <checkpoint.bin> <tokenizer.bin> <stories>
--                              <shard.bin> [-j <tasks>]
--
--  tinystories.py's pretokenize for one shard, with run.c's encode ()
--  (Llamada.Data.Pretokenize); the checkpoint gives the vocabulary's size,
--  as run.c takes it.
--
--    llamada_train eval <checkpoint.bin> <shard.bin> <windows.txt>
--                       [-j <tasks>]
--
--  train.py's estimate_loss on the windows listed (Llamada.Evaluation):
--  "window <k> start <s> loss <loss>" for each, then their mean and its
--  standard error.  -j sets how many tasks run at once (by default, one
--  per processor); the output is the same whatever it is.
procedure Llamada_Train is
   use Ada.Command_Line;
   use Ada.Text_IO;
   use type Ada.Real_Time.Time;

   Usage_Error : exception;

   procedure Usage is
   begin
      Put_Line
        (Standard_Error,
         "usage: llamada_train pretokenize <checkpoint.bin> <tokenizer.bin>"
         & " <stories> <shard.bin> [-j <tasks>]"
         & ASCII.LF
         & "       llamada_train eval <checkpoint.bin> <shard.bin>"
         & " <windows.txt> [-j <tasks>]");
      Set_Exit_Status (Failure);
   end Usage;

   function Trim (S : String) return String is
     (Ada.Strings.Fixed.Trim (S, Ada.Strings.Left));

   --  The positional arguments, and -j's value if it is last.
   Positional : Natural := Argument_Count;
   Workers    : Positive :=
     Positive (System.Multiprocessors.Number_Of_CPUs);

   Start : constant Ada.Real_Time.Time := Ada.Real_Time.Clock;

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
      Max_Seq_Len : Positive;
   begin
      Llamada.Data.Read_Windows (Windows, Max_Seq_Len, Starts);
      if Max_Seq_Len /= Cfg.Seq_Len then
         raise Llamada.Data.Format_Error with
           Windows & ": windows of" & Max_Seq_Len'Image
           & " positions, but the model's context is" & Cfg.Seq_Len'Image;
      end if;
      if Starts'Length = 0 then
         raise Llamada.Data.Format_Error with Windows & ": no windows";
      end if;
      Llamada.Data.Read_Shard (Shard, Ids);
      Engine.Load (Checkpoint, W);

      declare
         Losses : Eval.Loss_Array (Starts'Range);
         N      : constant Long_Float := Long_Float (Losses'Length);
         Sum    : Long_Float := 0.0;
         Mean   : Long_Float;
         Square : Long_Float := 0.0;
         Error  : Long_Float := 0.0;
      begin
         Eval.Window_Losses (W, Ids.all, Starts.all, Workers, Losses);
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

begin
   if Positional >= 2 and then Argument (Positional - 1) = "-j" then
      begin
         Workers := Positive'Value (Argument (Positional));
      exception
         when Constraint_Error =>
            raise Usage_Error;
      end;
      Positional := Positional - 2;
   end if;

   if Positional = 5 and then Argument (1) = "pretokenize" then
      Pretokenize (Argument (2), Argument (3), Argument (4), Argument (5));
   elsif Positional = 4 and then Argument (1) = "eval" then
      Eval (Argument (2), Argument (3), Argument (4));
   else
      raise Usage_Error;
   end if;
exception
   when Usage_Error =>
      Usage;
   when E : Llamada.Model.Format_Error
          | Llamada.Tokenizer.Format_Error
          | Llamada.Data.Format_Error
          | Ada.IO_Exceptions.Name_Error =>
      Put_Line
        (Standard_Error,
         "llamada_train: " & Ada.Exceptions.Exception_Message (E));
      Set_Exit_Status (Failure);
end Llamada_Train;
