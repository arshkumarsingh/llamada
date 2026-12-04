with Ada.Exceptions;

procedure Llamada.Parallel_For (Items : Natural; Workers : Positive) is
   use Ada.Exceptions;

   --  Written by the first task that fails, and only by it, then read here
   --  after every task has ended (an end the caller waits for).
   Failure : Exception_Occurrence;

   protected Queue is
      --  A task's number, 1 for the first to ask, 2 for the next, ...
      procedure Join (Worker : out Positive);
      --  The next item, or 0 when none is left or a task has failed.
      procedure Take (Item : out Natural);
      --  Stop handing out items; First is True for the first failure.
      procedure Stop (First : out Boolean);
      function Failed return Boolean;
   private
      Joined  : Natural := 0;
      Next    : Positive := 1;
      Stopped : Boolean := False;
   end Queue;

   protected body Queue is

      procedure Join (Worker : out Positive) is
      begin
         Joined := Joined + 1;
         Worker := Joined;
      end Join;

      procedure Take (Item : out Natural) is
      begin
         if Stopped or else Next > Items then
            Item := 0;
         else
            Item := Next;
            Next := Next + 1;
         end if;
      end Take;

      procedure Stop (First : out Boolean) is
      begin
         First := not Stopped;
         Stopped := True;
      end Stop;

      function Failed return Boolean is (Stopped);

   end Queue;

   task type Runner;

   task body Runner is
      Worker : Positive;
      Item   : Natural;
   begin
      Queue.Join (Worker);
      loop
         Queue.Take (Item);
         exit when Item = 0;
         Work (Item, Worker);
      end loop;
   exception
      when E : others =>
         declare
            First : Boolean;
         begin
            Queue.Stop (First);
            if First then
               Save_Occurrence (Failure, E);
            end if;
         end;
   end Runner;

begin
   if Items = 0 then
      return;
   end if;
   declare
      --  No more tasks than items, so every task's number is a worker.
      Runners : array (1 .. Positive'Min (Workers, Items)) of Runner;
      pragma Unreferenced (Runners);
   begin
      null;  --  leaving the block waits for every task to end
   end;
   if Queue.Failed then
      Reraise_Occurrence (Failure);
   end if;
end Llamada.Parallel_For;
