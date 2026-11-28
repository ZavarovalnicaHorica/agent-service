"""Compatibility entry point for your original test DocumentService.
The replacement exposes document, claim, policy, risk and review mock APIs.
"""
from mock_server import make_server

if __name__=='__main__':
    server=make_server()
    print('Mock services running on http://127.0.0.1:8001',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
