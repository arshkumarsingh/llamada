with Llamada.Parallel_For;

package body Llamada.Evaluation is

   use T.E.S;

   procedure Window_Loss
     (W      : T.E.Weights;
      A      : in out T.Activations;
      Ids    : Data.Id_Array;
      Starts : Data.Offset_Array;
      K      : Positive;
      Mean   : out Real;
      On     : access constant T.Device_Weights := null)
   is
      Length  : constant Positive := Natural (Position'Last) + 1;
      Vocab   : constant Positive := Natural (Vocab_Index'Last) + 1;
      Start   : constant Natural := Starts (K);
      Inputs  : T.Token_Sequence (Position);
      Targets : T.Token_Sequence (Position);
      Each    : T.Position_Values (Position);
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
      T.Forward (W, A, Inputs, On);
      T.Loss (A, Targets, Each, Mean);
   end Window_Loss;

   procedure Window_Losses
     (W       : T.E.Weights;
      Ids     : Data.Id_Array;
      Starts  : Data.Offset_Array;
      Workers : Positive;
      Losses  : out Loss_Array;
      On      : access constant T.Device_Weights := null)
   is
      --  Parallel_For runs no more tasks than windows.
      Tasks  : constant Positive :=
        Positive'Min (Workers, Positive'Max (1, Starts'Length));

      type Activations_Array is array (1 .. Tasks) of T.Activations;
      type Activations_Array_Ref is access Activations_Array;
      Acts : constant Activations_Array_Ref := new Activations_Array;

      procedure Work (Item : Positive; Worker : Positive) is
         K : constant Positive := Starts'First + (Item - 1);
      begin
         Window_Loss (W, Acts (Worker), Ids, Starts, K, Losses (K), On);
      end Work;

      procedure Run_All is new Llamada.Parallel_For (Work);
   begin
      for A of Acts.all loop
         T.Allocate (A);
      end loop;
      Run_All (Starts'Length, Tasks);
   end Window_Losses;

end Llamada.Evaluation;
