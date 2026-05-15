#!/usr/bin/env python3
"""Database migration management script."""

import argparse
import asyncio
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.core.logging import setup_logging, get_logger
from src.core.config import settings

setup_logging()
logger = get_logger(__name__)


def run_alembic_command(args: list) -> int:
    """Run an alembic command."""
    import subprocess
    
    alembic_dir = project_root / "src" / "database"
    python_exe = sys.executable
    cmd = [python_exe, "-m", "alembic"] + args
    
    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=alembic_dir)
    return result.returncode


def check_postgres() -> bool:
    """Check if PostgreSQL container is running."""
    import subprocess
    
    result = subprocess.run(
        ["docker", "ps"],
        capture_output=True,
        text=True
    )
    
    if "fraud_detection_db" not in result.stdout:
        logger.warning("⚠️  PostgreSQL container not running!")
        logger.info("Start it with: docker-compose up -d postgres")
        return False
    return True


def cmd_status():
    """Show migration status."""
    logger.info("Current migration status:")
    run_alembic_command(["current"])
    
    logger.info("\nMigration history:")
    run_alembic_command(["history", "--verbose"])


def cmd_upgrade():
    """Run all pending migrations."""
    if not check_postgres():
        return 1
    
    logger.info("Running migrations...")
    result = run_alembic_command(["upgrade", "head"])
    
    if result == 0:
        logger.info("✓ Migrations complete")
    return result


def cmd_downgrade():
    """Rollback last migration."""
    if not check_postgres():
        return 1
    
    logger.warning("Rolling back one migration...")
    result = run_alembic_command(["downgrade", "-1"])
    
    if result == 0:
        logger.info("✓ Rollback complete")
    return result


def cmd_revision(message: str):
    """Create new migration."""
    logger.info(f"Creating new migration: {message}")
    result = run_alembic_command(["revision", "-m", message])
    
    if result == 0:
        logger.info("✓ Migration created")
    return result


def cmd_autogenerate(message: str):
    """Auto-generate migration from model changes."""
    if not check_postgres():
        return 1
    
    logger.info(f"Auto-generating migration: {message}")
    result = run_alembic_command(["revision", "--autogenerate", "-m", message])
    
    if result == 0:
        logger.info("✓ Migration auto-generated")
        logger.warning("Review the migration file before applying!")
        logger.info("Then run: python scripts/manage_migrations.py upgrade")
    return result


def cmd_reset():
    """Reset database (drop all tables)."""
    if not check_postgres():
        return 1
    
    logger.error("⚠️  WARNING: This will drop all tables!")
    response = input("Are you sure? (y/N): ")
    
    if response.lower() in ['y', 'yes']:
        logger.warning("Rolling back all migrations...")
        result = run_alembic_command(["downgrade", "base"])
        
        if result == 0:
            logger.info("✓ Database reset complete")
        return result
    else:
        logger.info("Cancelled.")
        return 0


def cmd_init():
    """Initialize database for first time."""
    if not check_postgres():
        return 1
    
    logger.info("Initializing database...")
    result = run_alembic_command(["upgrade", "head"])
    
    if result == 0:
        logger.info("✓ Database initialized")
        logger.info(f"\nDatabase URL: {settings.database_url}")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Database migration management for fraud detection system"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Status command
    subparsers.add_parser('status', help='Show current migration status')
    
    # Upgrade command
    subparsers.add_parser('upgrade', help='Run all pending migrations')
    
    # Downgrade command
    subparsers.add_parser('downgrade', help='Rollback last migration')
    
    # Revision command
    revision_parser = subparsers.add_parser('revision', help='Create new migration')
    revision_parser.add_argument('-m', '--message', required=True, help='Migration message')
    
    # Autogenerate command
    auto_parser = subparsers.add_parser('autogenerate', help='Auto-generate from model changes')
    auto_parser.add_argument('-m', '--message', required=True, help='Migration message')
    
    # Reset command
    subparsers.add_parser('reset', help='Reset database (drop all tables)')
    
    # Init command
    subparsers.add_parser('init', help='Initialize database for first time')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 0
    
    # Route to appropriate command
    commands = {
        'status': cmd_status,
        'upgrade': cmd_upgrade,
        'downgrade': cmd_downgrade,
        'revision': lambda: cmd_revision(args.message),
        'autogenerate': lambda: cmd_autogenerate(args.message),
        'reset': cmd_reset,
        'init': cmd_init,
    }
    
    if args.command in commands:
        return commands[args.command]()
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
