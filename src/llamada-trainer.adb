with Ada.Directories;
with Ada.Real_Time;
with Ada.Streams.Stream_IO;

with Llamada.Evaluation;
with Llamada.Parallel_For;

package body Llamada.Trainer is

   use T.E.S;

   package Eval is new Llamada.Evaluation (T);

   procedure Allocate
     (W       : T.E.Weights;
      Workers : Positive;
      Space   : out Workspace_Ref;
      On_GPU  : Boolean := False) is
   begin
      Space := new Workspace (Workers);
      Space.On_GPU := On_GPU;
      for TS of Space.Tasks loop
         T.Allocate (TS.A);
         T.Allocate (TS.B);
         T.Allocate_Gradients (W, TS.G);
         if On_GPU then
            Llamada.GPU.Create (TS.A.Device);
            T.Allocate (W, TS.DG);
         end if;
      end loop;
      if On_GPU then
         T.Allocate (W, Space.Sum);
      end if;
   end Allocate;

   --  The windows' gradients go into G in window order: Wait (K) returns
   --  once every window before K has called Pass.  A window that isn't
   --  next waits in Retry, and each Pass looks at every window waiting
   --  there once (Released counts them down), lets the next one go and
   --  puts the others back.  Open_All, when a task fails, lets every
   --  window go, so none waits for one that will never be added.
   protected type Turns is
      entry Wait (Item : Positive);
      procedure Pass;
      procedure Open_All;
      function Abandoned return Boolean;
   private
      entry Retry (Item : Positive);
      Next     : Positive := 1;
      Released : Natural := 0;
      Stopped  : Boolean := False;
   end Turns;

   protected body Turns is

      entry Wait (Item : Positive) when True is
      begin
         if not Stopped and then Item /= Next then
            requeue Retry;
         end if;
      end Wait;

      entry Retry (Item : Positive) when Released > 0 or else Stopped is
      begin
         if Released > 0 then
            Released := Released - 1;
         end if;
         if not Stopped and then Item /= Next then
            requeue Retry;
         end if;
      end Retry;

      procedure Pass is
      begin
         Next := Next + 1;
         Released := Retry'Count;
      end Pass;

      procedure Open_All is
      begin
         Stopped := True;
      end Open_All;

      function Abandoned return Boolean is (Stopped);

   end Turns;

   procedure Batch_Gradient
     (W       : T.E.Weights;
      Ids     : Data.Id_Array;
      Starts  : Data.Offset_Array;
      Count   : Positive;
      Space   : in out Workspace;
      Workers : Positive;
      G       : T.E.Weights;
      Losses  : out Loss_Array;
      Spent   : out Times;
      On      : access constant T.Device_Weights := null)
   is
      use Ada.Real_Time;

      Length : constant Positive := Natural (Position'Last) + 1;
      Vocab  : constant Positive := Natural (Vocab_Index'Last) + 1;
      --  Parallel_For runs no more tasks than windows.
      Tasks  : constant Positive := Positive'Min (Workers, Starts'Length);
      Turn   : Turns;

      type Duration_Array is array (Starts'Range) of Duration;
      Forward_Times  : Duration_Array;
      Backward_Times : Duration_Array;

      procedure Work (Item : Positive; Worker : Positive) is
         K       : constant Positive := Starts'First + (Item - 1);
         Start   : constant Natural := Starts (K);
         TS      : Task_Space renames Space.Tasks (Worker);
         Inputs  : T.Token_Sequence (Position);
         Targets : T.Token_Sequence (Position);
         Each    : T.Position_Values (Position);
         Mean    : Real;
         Began   : Time := Clock;
      begin
         --  The window is Ids (Start .. Start + Length).
         if Start > Ids'Last - Length then
            raise Data.Format_Error with
              "window" & Positive'Image (K) & " at" & Natural'Image (Start)
              & " runs past the shard's" & Natural'Image (Ids'Length)
              & " ids";
         end if;
         for P in Position loop
            declare
               At_P : constant Natural := Start + Natural (P);
               X    : constant Natural := Natural (Ids (At_P));
               Y    : constant Natural := Natural (Ids (At_P + 1));
            begin
               if Natural'Max (X, Y) >= Vocab then
                  raise Data.Format_Error with
                    "window" & Positive'Image (K) & ": id"
                    & Natural'Image (Natural'Max (X, Y))
                    & " is not in the model's vocabulary";
               end if;
               Inputs (P) := Vocab_Index (X);
               Targets (P) := Vocab_Index (Y);
            end;
         end loop;
         T.Forward (W, TS.A, Inputs, On);
         T.Loss (TS.A, Targets, Each, Mean);
         Losses (K) := Mean;
         Forward_Times (K) := To_Duration (Clock - Began);

         Began := Clock;
         if On = null then
            T.Zero_Gradients (TS.G);
            T.Backward (W, TS.A, Inputs, Targets, TS.G, TS.B, Count);
         else
            T.Zero (TS.DG, TS.A.Device);
            T.Backward
              (W, TS.A, Inputs, Targets, TS.G, TS.B, Count, On,
               TS.DG'Access);
            --  Its kernels queued on this task's stream: done before the
            --  window's turn, so that the turn holds no one up.
            Llamada.GPU.Synchronize (TS.A.Device);
         end if;
         Backward_Times (K) := To_Duration (Clock - Began);

         Turn.Wait (Item);
         if Turn.Abandoned then
            return;  --  another window failed; Parallel_For raises its error
         end if;
         Began := Clock;
         if On = null then
            T.Add_Gradients (G, TS.G);
         else
            --  On this task's stream, which Add waits for: done before
            --  the next window's turn.
            T.Add (Space.Sum, TS.DG, TS.A.Device);
         end if;
         Backward_Times (K) :=
           Backward_Times (K) + To_Duration (Clock - Began);
         Turn.Pass;
      exception
         when others =>
            Turn.Open_All;
            raise;
      end Work;

      procedure Run_All is new Llamada.Parallel_For (Work);
   begin
      T.Zero_Gradients (G);
      if On /= null then
         T.Zero (Space.Sum, Space.Tasks (1).A.Device);
      end if;
      Run_All (Starts'Length, Tasks);
      if On /= null then
         T.Download (Space.Sum, G, Space.Tasks (1).A.Device);
      end if;
      Spent := (others => 0.0);
      for K in Starts'Range loop
         Spent.Forward := Spent.Forward + Forward_Times (K);
         Spent.Backward := Spent.Backward + Backward_Times (K);
      end loop;
   end Batch_Gradient;

   procedure Estimate_Loss
     (S       : Settings;
      W       : T.E.Weights;
      Ids     : Data.Id_Array;
      Starts  : Data.Offset_Array;
      Space   : in out Workspace;
      Workers : Positive;
      Mean    : out Real;
      On      : access constant T.Device_Weights := null)
   is
      N      : constant Positive := S.Eval_Iters * S.Batch_Size;
      Losses : Loss_Array (1 .. N);
      --  Parallel_For runs no more tasks than windows.
      Tasks  : constant Positive := Positive'Min (Workers, N);
      Sum    : Long_Float := 0.0;

      procedure Work (Item : Positive; Worker : Positive) is
      begin
         Eval.Window_Loss
           (W, Space.Tasks (Worker).A, Ids, Starts,
            Starts'First + (Item - 1), Losses (Item), On);
      end Work;

      procedure Run_All is new Llamada.Parallel_For (Work);
   begin
      Run_All (N, Tasks);
      for K in 1 .. S.Eval_Iters loop
         declare
            First : constant Positive := (K - 1) * S.Batch_Size + 1;
            Batch : Long_Float := 0.0;
         begin
            for B in First .. First + S.Batch_Size - 1 loop
               Batch := Batch + Long_Float (Losses (B));
            end loop;
            --  losses[k] = loss.item (): the batch's mean, as a float.
            Sum := Sum + Long_Float (Real (Batch / Long_Float (S.Batch_Size)));
         end;
      end loop;
      Mean := Real (Sum / Long_Float (S.Eval_Iters));
   end Estimate_Loss;

   function Learning_Rate (S : Settings; Iter : Natural) return Long_Float is
     (if S.Decay_LR
      then T.Learning_Rate
             ((Learning_Rate  => S.Learning_Rate,
               Warmup_Iters   => S.Warmup_Iters,
               LR_Decay_Iters => S.Max_Iters,
               Min_LR         => 0.0),
              Iter)
      else S.Learning_Rate);

   procedure Clip
     (S       : Settings;
      G       : T.E.Weights;
      Norm    : out Long_Float;
      Clipped : out Boolean) is
   begin
      if S.Grad_Clip = 0.0 then
         Norm := 0.0;
         Clipped := False;
      else
         T.Clip_Gradients (G, S.Grad_Clip, Norm);
         --  Clip_Gradients' coefficient, min (1, clip / (norm + 1e-6)).
         Clipped := S.Grad_Clip / (Norm + 1.0E-6) < 1.0;
      end if;
   end Clip;

   procedure Step
     (S      : Settings;
      W      : T.E.Weights;
      G      : T.E.Weights;
      State  : in out T.Optimizer_State;
      LR     : Long_Float) is
   begin
      T.Step
        (W, G, State, LR,
         (Beta1        => S.Beta1,
          Beta2        => S.Beta2,
          Weight_Decay => S.Weight_Decay,
          others       => <>));
   end Step;

   procedure Save
     (Dir   : String;
      W     : T.E.Weights;
      State : T.Optimizer_State;
      Rope  : Vector_Access;
      Best  : Real)
   is
      package SIO renames Ada.Streams.Stream_IO;

      Model_Path : constant String := Ada.Directories.Compose (Dir, "model");
      Saved_Path : constant String := Ada.Directories.Compose (Dir, "ckpt");
      F          : SIO.File_Type;

      --  Tmp in Path's place.  Rename won't replace a file, so the last
      --  one goes first: a run stopped in between leaves Tmp, whole.
      procedure Replace (Tmp, Path : String) is
      begin
         if Ada.Directories.Exists (Path) then
            Ada.Directories.Delete_File (Path);
         end if;
         Ada.Directories.Rename (Tmp, Path);
      end Replace;
   begin
      Ada.Directories.Create_Path (Dir);
      SIO.Create (F, SIO.Out_File, Model_Path & ".bin.tmp");
      T.E.Write_Checkpoint (F, W, Rope);
      SIO.Close (F);
      SIO.Create (F, SIO.Out_File, Saved_Path & ".bin.tmp");
      Model.Write_Saved_Prefix (F, State.Step, Best);
      T.E.Write_Checkpoint (F, W, Rope);
      T.E.Write_Tensors (F, State.M);
      T.E.Write_Tensors (F, State.V);
      SIO.Close (F);
      Replace (Model_Path & ".bin.tmp", Model_Path & ".bin");
      Replace (Saved_Path & ".bin.tmp", Saved_Path & ".bin");
   exception
      when others =>
         if SIO.Is_Open (F) then
            SIO.Close (F);
         end if;
         raise;
   end Save;

   procedure Load_Saved
     (Path  : String;
      W     : out T.E.Weights;
      State : out T.Optimizer_State;
      Rope  : out Vector_Access;
      Best  : out Real)
   is
      use type Model.Config;
      R    : Model.Reader;
      Cfg  : Model.Config;
      Done : Natural;
   begin
      Model.Open_Saved (R, Path, Cfg, Done, Best);
      if Cfg /= T.E.S.Cfg then
         raise Model.Format_Error with
           Path & ": not the model these shapes were made for";
      end if;
      T.E.Read_Weights (R, W);
      Rope := Model.Rope (R);
      T.Allocate (W, State);
      T.E.Read_Tensors (R, State.M);
      T.E.Read_Tensors (R, State.V);
      State.Step := Done;
      Model.Close (R);
      --  AdamW takes their square roots.
      if not T.E.Not_Negative (State.V) then
         raise Model.Format_Error with
           Path & ": a second moment below 0, or not a number: not a"
           & " checkpoint llamada_train saved";
      end if;
   exception
      when others =>
         Model.Abandon (R);
         raise;
   end Load_Saved;

end Llamada.Trainer;
