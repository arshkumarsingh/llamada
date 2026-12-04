--  Work on items 1 .. Items with up to Workers Ada tasks at once.  Each item
--  is worked on by exactly one task, in an order that depends on timing;
--  Worker (1 .. Workers) says which task a call runs in, so that it can use
--  that task's own scratch space.  A caller that writes each item's result
--  to its own place, and combines them in item order afterwards, gets the
--  same result whatever Workers is.
--
--  If a call raises an exception, no item is started after it, and once
--  every task has stopped, the first exception raised is raised again here
--  (an exception that ends an Ada task is otherwise lost).
generic
   with procedure Work (Item : Positive; Worker : Positive);
procedure Llamada.Parallel_For (Items : Natural; Workers : Positive);
