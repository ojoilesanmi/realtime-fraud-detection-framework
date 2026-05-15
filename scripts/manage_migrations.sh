#!/bin/bash
# Database migration helper script

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
ALEMBIC_DIR="$PROJECT_ROOT/src/database"
PYTHON_EXE="$PROJECT_ROOT/.venv/bin/python"

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Fraud Detection Database Migrations${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# Function to show usage
show_usage() {
    echo "Usage: $0 [command]"
    echo ""
    echo "Commands:"
    echo "  status       - Show current migration status"
    echo "  upgrade      - Run all pending migrations"
    echo "  downgrade    - Rollback last migration"
    echo "  revision     - Create new migration (requires message: -m 'message')"
    echo "  autogenerate - Create auto migration from model changes"
    echo "  reset        - Reset database (drop all tables and recreate)"
    echo "  init         - Initialize database for first time"
    echo ""
    echo "Examples:"
    echo "  $0 status"
    echo "  $0 upgrade"
    echo "  $0 revision -m 'Add user table'"
    echo "  $0 autogenerate -m 'Add new fields'"
    echo ""
}

# Check if Docker PostgreSQL is running
check_postgres() {
    if ! docker ps | grep -q fraud_detection_db; then
        echo -e "${YELLOW}⚠️  PostgreSQL container not running!${NC}"
        echo "Start it with: docker-compose up -d postgres"
        exit 1
    fi
}

# Change to alembic directory
cd "$ALEMBIC_DIR"

# Parse command
case "${1:-status}" in
    status)
        echo -e "${GREEN}Current migration status:${NC}"
        "$PYTHON_EXE" -m alembic current
        echo ""
        echo -e "${GREEN}Migration history:${NC}"
        "$PYTHON_EXE" -m alembic history --verbose
        ;;
    
    upgrade)
        check_postgres
        echo -e "${GREEN}Running migrations...${NC}"
        "$PYTHON_EXE" -m alembic upgrade head
        echo -e "${GREEN}✓ Migrations complete${NC}"
        ;;
    
    downgrade)
        check_postgres
        echo -e "${YELLOW}Rolling back one migration...${NC}"
        "$PYTHON_EXE" -m alembic downgrade -1
        echo -e "${GREEN}✓ Rollback complete${NC}"
        ;;
    
    revision)
        # Get message from -m flag
        shift
        MESSAGE=""
        while getopts "m:" opt; do
            case $opt in
                m) MESSAGE="$OPTARG" ;;
            esac
        done
        
        if [ -z "$MESSAGE" ]; then
            echo -e "${RED}Error: Migration message required${NC}"
            echo "Usage: $0 revision -m 'Your message here'"
            exit 1
        fi
        
        echo -e "${GREEN}Creating new migration: $MESSAGE${NC}"
        "$PYTHON_EXE" -m alembic revision -m "$MESSAGE"
        echo -e "${GREEN}✓ Migration created${NC}"
        ;;
    
    autogenerate)
        check_postgres
        shift
        MESSAGE=""
        while getopts "m:" opt; do
            case $opt in
                m) MESSAGE="$OPTARG" ;;
            esac
        done
        
        if [ -z "$MESSAGE" ]; then
            echo -e "${RED}Error: Migration message required${NC}"
            echo "Usage: $0 autogenerate -m 'Your message here'"
            exit 1
        fi
        
        echo -e "${GREEN}Auto-generating migration: $MESSAGE${NC}"
        "$PYTHON_EXE" -m alembic revision --autogenerate -m "$MESSAGE"
        echo -e "${GREEN}✓ Migration auto-generated${NC}"
        echo ""
        echo -e "${YELLOW}Review the migration file before applying!${NC}"
        echo "Then run: $0 upgrade"
        ;;
    
    reset)
        check_postgres
        echo -e "${RED}⚠️  WARNING: This will drop all tables!${NC}"
        read -p "Are you sure? (y/N): " confirm
        if [[ $confirm == [yY] || $confirm == [yY][eE][sS] ]]; then
            echo -e "${YELLOW}Rolling back all migrations...${NC}"
            "$PYTHON_EXE" -m alembic downgrade base
            echo -e "${GREEN}✓ Database reset complete${NC}"
        else
            echo "Cancelled."
        fi
        ;;
    
    init)
        check_postgres
        echo -e "${GREEN}Initializing database...${NC}"
        "$PYTHON_EXE" -m alembic upgrade head
        echo -e "${GREEN}✓ Database initialized${NC}"
        ;;
    
    help|--help|-h)
        show_usage
        ;;
    
    *)
        echo -e "${RED}Unknown command: $1${NC}"
        show_usage
        exit 1
        ;;
esac
