# aclarai Scheduler

> **Legacy service.** The [chat client](../../README.md) runs independently. Use the [service development guide](../../release/README.md#legacy-service-development) before working on this deployment.

This service is responsible for running periodic background tasks within the aclarai ecosystem, such as vault synchronization and concept embedding refreshes. It uses APScheduler to execute jobs based on cron schedules defined in the central configuration.

For more details, see the main documentation:
- [Scheduler System Component Overview](../../docs/components/scheduler_system.md)
- [Scheduler Setup Guide](../../docs/guides/scheduler_setup_guide.md)
