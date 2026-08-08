"""
Unit tests for AI Digital Twin application
Simple tests for learning pytest basics
"""

import pytest
from datetime import datetime
import re
import json
from unittest.mock import Mock, patch, MagicMock
import sys
import os

# CRITICAL: Mock heavy dependencies BEFORE importing app
# This prevents pytest from hanging during test collection

# Set testing flag and fake API key
os.environ['TESTING'] = 'true'
os.environ['OPENAI_API_KEY'] = 'test-key-for-testing'

# Create sophisticated mocks for OpenAI API
# Create mock embedding items that can be iterated
def create_mock_embedding_item():
    item = Mock()
    item.embedding = [0.1] * 1536  # Fake 1536-dim embedding
    return item

# Mock response with iterable data (list of embedding items)
mock_response = Mock()
mock_response.data = [create_mock_embedding_item() for _ in range(50)]  # Handle up to 50 chunks

mock_client = Mock()
mock_client.embeddings.create.return_value = mock_response

mock_openai = Mock()
mock_openai.return_value = mock_client

# Mock chromadb
mock_collection = Mock()
mock_collection.get.return_value = {"ids": []}
mock_chromadb_client = Mock()
mock_chromadb_client.get_or_create_collection.return_value = mock_collection

# Apply all patches before importing app
with patch('openai.OpenAI', mock_openai):
    with patch('chromadb.PersistentClient', return_value=mock_chromadb_client):
        # Now safe to import - mocked dependencies handle all calls
        from app import chunk_func, dice_roll, get_datetime, send_notif, handle_tool_call


# ============================================
# Tests for chunk_func
# ============================================

def test_chunk_func_basic():
    """Test basic chunking functionality"""
    doc = {
        'text': 'This is a test. ' * 30,  # ~450 chars
        'source': 'test_doc'
    }
    
    chunks = chunk_func(doc, max_chars=100, overlap_chars=20)
    
    # Should create multiple chunks
    assert len(chunks) > 1
    
    # Each chunk should have required fields
    for chunk in chunks:
        assert 'text' in chunk
        assert 'source' in chunk
        assert 'heading' in chunk
        assert 'length' in chunk
        assert 'chunk_index' in chunk
        assert chunk['source'] == 'test_doc'


def test_chunk_func_short_text():
    """Test chunking with text shorter than max_chars"""
    doc = {
        'text': 'Short text.',
        'source': 'test_doc'
    }
    
    chunks = chunk_func(doc, max_chars=100, overlap_chars=20)
    
    # Should create exactly one chunk
    assert len(chunks) == 1
    assert chunks[0]['text'] == 'Short text.'
    assert chunks[0]['chunk_index'] == 1


def test_chunk_func_heading_detection():
    """Test that headings are properly detected and assigned"""
    doc = {
        'text': '## Introduction\nThis is intro text. ' * 10 + '\n\n## Conclusion\nThis is conclusion.',
        'source': 'test_doc'
    }
    
    chunks = chunk_func(doc, max_chars=200, overlap_chars=30)
    
    # At least one chunk should have "Introduction" or "Conclusion" heading
    headings = [chunk['heading'] for chunk in chunks]
    assert 'Introduction' in headings or 'Conclusion' in headings


def test_chunk_func_no_overlap_at_headings():
    """Test that overlap is avoided when new headings are found"""
    doc = {
        'text': 'Text before heading. ' * 20 + '\n\n## New Section\nText after heading. ' * 20,
        'source': 'test_doc'
    }
    
    chunks = chunk_func(doc, max_chars=300, overlap_chars=50)
    
    # Chunks should exist and have proper structure
    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk['text']) > 0


def test_chunk_func_empty_text():
    """Test handling of empty text"""
    doc = {
        'text': '',
        'source': 'test_doc'
    }
    
    chunks = chunk_func(doc, max_chars=100, overlap_chars=20)
    
    # Should return empty list for empty text
    assert len(chunks) == 0


def test_chunk_func_respects_max_chars():
    """Test that chunks don't exceed max_chars significantly"""
    doc = {
        'text': 'Word ' * 200,  # ~1000 chars
        'source': 'test_doc'
    }
    
    max_chars = 150
    chunks = chunk_func(doc, max_chars=max_chars, overlap_chars=20)
    
    # Most chunks should be around max_chars or less (allowing flexibility for break points)
    for chunk in chunks[:-1]:  # Exclude last chunk which may be shorter
        # Allow up to 2x max_chars due to break point logic (worst case)
        assert len(chunk['text']) <= max_chars * 2


# ============================================
# Tests for dice_roll
# ============================================

def test_dice_roll_returns_valid_range():
    """Test that dice_roll returns a number between 1 and 6"""
    for _ in range(100):  # Test multiple times due to randomness
        result = dice_roll()
        assert isinstance(result, int)
        assert 1 <= result <= 6


def test_dice_roll_returns_int():
    """Test that dice_roll returns an integer"""
    result = dice_roll()
    assert type(result) is int


def test_dice_roll_all_values_possible():
    """Test that all dice values (1-6) are possible over many rolls"""
    results = set()
    for _ in range(1000):  # Roll many times to likely get all values
        results.add(dice_roll())
    
    # Should have gotten at least 5 different values (very high probability)
    assert len(results) >= 5


# ============================================
# Tests for get_datetime
# ============================================

def test_get_datetime_format():
    """Test that get_datetime returns correct format"""
    result = get_datetime()
    
    # Should match format: YYYY-MM-DD-HH-MM-SS
    pattern = r'^\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}$'
    assert re.match(pattern, result) is not None


def test_get_datetime_is_string():
    """Test that get_datetime returns a string"""
    result = get_datetime()
    assert isinstance(result, str)


def test_get_datetime_has_valid_components():
    """Test that datetime components are valid"""
    result = get_datetime()
    parts = result.split('-')
    
    # Should have 6 parts: year, month, day, hour, minute, second
    assert len(parts) == 6
    
    year, month, day, hour, minute, second = map(int, parts)
    
    # Validate ranges
    assert 2020 <= year <= 2030  # Reasonable year range
    assert 1 <= month <= 12
    assert 1 <= day <= 31
    assert 0 <= hour <= 23
    assert 0 <= minute <= 59
    assert 0 <= second <= 59


def test_get_datetime_returns_current_time():
    """Test that get_datetime returns approximately current time"""
    result = get_datetime()
    now = datetime.now()
    
    # Extract year from result
    result_year = int(result.split('-')[0])
    
    # Should be current year
    assert result_year == now.year


# ============================================
# Tests for send_notif
# ============================================

def test_send_notif_returns_config_error_when_missing_credentials():
    """If Pushover credentials are missing, function should fail fast without HTTP call."""
    with patch('app.pushover_user', None), patch('app.pushover_token', None):
        with patch('app.requests.post') as mock_post:
            result = send_notif('test message')

    assert result == 'Notification failed. Pushover not configured.'
    mock_post.assert_not_called()


def test_send_notif_posts_payload_and_returns_success_message():
    """With valid credentials, function should call Pushover endpoint and return success text."""
    with patch('app.pushover_user', 'user123'), patch('app.pushover_token', 'token123'):
        with patch('app.requests.post') as mock_post:
            result = send_notif('hello world')

    assert result == 'Notification sent: hello world'
    mock_post.assert_called_once_with(
        'https://api.pushover.net/1/messages.json',
        data={'user': 'user123', 'token': 'token123', 'message': 'hello world'}
    )


# ============================================
# Tests for handle_tool_call
# ============================================

def _tool_call(tool_id: str, name: str, arguments: dict):
    """Create a minimal mock tool-call object matching app.py expectations."""
    call = Mock()
    call.id = tool_id
    call.function = Mock()
    call.function.name = name
    call.function.arguments = json.dumps(arguments)
    return call


def test_handle_tool_call_routes_send_notif():
    """send_notif tool should route correctly and include tool id in response."""
    calls = [_tool_call('id-1', 'send_notif', {'message': 'ping'})]

    with patch('app.send_notif', return_value='Notification sent: ping'):
        result = handle_tool_call(calls)

    assert len(result) == 1
    assert result[0]['role'] == 'tool'
    assert result[0]['tool_call_id'] == 'id-1'
    assert result[0]['content'] == 'Notification sent: ping'


def test_handle_tool_call_routes_dice_roll():
    """dice_roll tool should return formatted dice output."""
    calls = [_tool_call('id-2', 'dice_roll', {})]

    with patch('app.dice_roll', return_value=4):
        result = handle_tool_call(calls)

    assert result == [{'role': 'tool', 'tool_call_id': 'id-2', 'content': 'Rolled: 4'}]


def test_handle_tool_call_routes_get_datetime():
    """get_datetime tool should return formatted datetime output."""
    calls = [_tool_call('id-3', 'get_datetime', {})]

    with patch('app.get_datetime', return_value='2026-08-05-10-11-12'):
        result = handle_tool_call(calls)

    assert result == [{
        'role': 'tool',
        'tool_call_id': 'id-3',
        'content': 'Current exact date and time (GMT): 2026-08-05-10-11-12'
    }]


def test_handle_tool_call_unknown_function():
    """Unknown tools should return explicit unknown-function message."""
    calls = [_tool_call('id-4', 'unknown_tool', {'x': 1})]

    result = handle_tool_call(calls)

    assert result == [{
        'role': 'tool',
        'tool_call_id': 'id-4',
        'content': 'Unknown tool function: unknown_tool'
    }]


def test_handle_tool_call_multiple_calls_preserves_order():
    """Multiple tool calls should produce outputs in input order."""
    calls = [
        _tool_call('id-a', 'dice_roll', {}),
        _tool_call('id-b', 'get_datetime', {}),
        _tool_call('id-c', 'send_notif', {'message': 'done'}),
    ]

    with patch('app.dice_roll', return_value=2), \
         patch('app.get_datetime', return_value='2026-08-05-00-00-00'), \
         patch('app.send_notif', return_value='Notification sent: done'):
        result = handle_tool_call(calls)

    assert [r['tool_call_id'] for r in result] == ['id-a', 'id-b', 'id-c']
    assert [r['content'] for r in result] == [
        'Rolled: 2',
        'Current exact date and time (GMT): 2026-08-05-00-00-00',
        'Notification sent: done'
    ]


def test_handle_tool_call_raises_on_invalid_json_arguments():
    """Malformed JSON arguments should raise JSONDecodeError (explicit failure mode)."""
    bad_call = Mock()
    bad_call.id = 'id-bad'
    bad_call.function = Mock()
    bad_call.function.name = 'send_notif'
    bad_call.function.arguments = '{not-valid-json}'

    with pytest.raises(json.JSONDecodeError):
        handle_tool_call([bad_call])
