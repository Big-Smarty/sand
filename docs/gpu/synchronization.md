# Synchronization

TaskGraph edges express happens-before; access declarations express stage/access/layout requirements. One queue and one flight serialize the persistent grid. Host writes occur only after the flight wait and are flushed before transfer. Every phase boundary is a separate node or has an explicit compute barrier.
