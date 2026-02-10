#!/bin/bash
# Quick status checker for factscore verification

echo "FactScore Verification Status"
echo "=============================="
echo ""

# Check if process is still running
if pgrep -f "factscore_verification.py" > /dev/null; then
    echo "Status: ✓ Running"
else
    echo "Status: ✗ Not running (may have completed or errored)"
fi

echo ""
echo "Latest log output:"
echo "------------------"
tail -10 /tmp/claude-945129506/-home-ms5267-NAIRR-2026/tasks/b8e1506.output

echo ""
echo "To see full output:"
echo "  tail -f /tmp/claude-945129506/-home-ms5267-NAIRR-2026/tasks/b8e1506.output"
echo ""
echo "To check detailed logs:"
echo "  tail -f logs/factscore_*.log"
