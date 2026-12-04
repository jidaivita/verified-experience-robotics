"""Bridge the author's Completion interface to our existing local chat model.

Preserves the original prompts, temperature, stop strings, and output limit.
Records raw output and any removal of a complete Markdown code fence.
"""
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


class LocalCompletionAdapter:
    SYSTEM = (
        'Complete the Python program requested at the end of the examples. '
        'Return only the new Python code continuation, without Markdown fences, '
        'explanation, imports, or repetition of the examples. Use the provided '
        'robot APIs. The execution environment already contains the imports and '
        'helper functions shown in the examples. Do not add comments.'
    )

    def __init__(self, service_file, key_file, output_dir, seed=0, max_calls=16):
        config = json.loads(Path(service_file).read_text())
        self.model = config['model']
        self.url = config['base_url'].rstrip('/') + '/chat/completions'
        self.key = Path(key_file).read_text().strip()
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.max_calls = max_calls
        self.records = []

    def create(self, *, prompt, stop, temperature, engine, max_tokens):
        if engine != self.model:
            raise ValueError('Official LMP engine differs from configured local model.')
        if len(self.records) >= self.max_calls:
            raise RuntimeError('Exceeded the predeclared per-episode model-call budget.')
        index = len(self.records)
        payload = {
            'model': self.model,
            'messages': [{'role': 'system', 'content': self.SYSTEM},
                         {'role': 'user', 'content': prompt}],
            'temperature': temperature, 'max_tokens': max_tokens, 'stop': stop,
            'seed': self.seed, 'chat_template_kwargs': {'enable_thinking': False},
        }
        body = json.dumps(payload).encode()
        record = {'index': index, 'request': payload,
                  'request_sha256': hashlib.sha256(body).hexdigest()}
        self.records.append(record)
        started = time.monotonic()
        try:
            request = urllib.request.Request(
                self.url, data=body,
                headers={'Authorization': 'Bearer ' + self.key,
                         'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=90) as response:
                reply = json.loads(response.read())
            record['response'] = reply
            choice = reply['choices'][0]
            raw = choice['message']['content']
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError('The model returned an empty code continuation.')
            code = raw.strip()
            record['removed_complete_code_fence'] = False
            lines = code.splitlines()
            if len(lines) >= 3 and lines[0] in ('```python', '```') and lines[-1] == '```':
                code = '\n'.join(lines[1:-1])
                record['removed_complete_code_fence'] = True
            record['normalized_code'] = code
            if choice.get('finish_reason') == 'length':
                raise ValueError('Model continuation exhausted its token limit.')
            return {'choices': [{'text': code}]}
        except Exception as exc:
            record['error_type'] = type(exc).__name__
            record['error'] = str(exc)
            raise
        finally:
            record['wall_seconds'] = time.monotonic() - started
            (self.output / f'call_{index:03d}.json').write_text(json.dumps(record, indent=2))

    def summary(self):
        return {
            'model': self.model, 'call_count': len(self.records),
            'wall_seconds': sum(x.get('wall_seconds', 0) for x in self.records),
            'input_tokens': sum(x.get('response', {}).get('usage', {}).get('prompt_tokens', 0)
                                for x in self.records),
            'output_tokens': sum(x.get('response', {}).get('usage', {}).get('completion_tokens', 0)
                                 for x in self.records),
            'failed_calls': sum('error' in x for x in self.records),
            'max_calls': self.max_calls, 'seed': self.seed,
        }
