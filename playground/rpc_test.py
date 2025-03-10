# RPC CLIENT
import xmlrpc.client

class RPCClient:
    def __init__(self, server_url="http://localhost:8000/RPC2"):
        self.server_url = server_url
        self.proxy = xmlrpc.client.ServerProxy(self.server_url, allow_none=True)
        
    def call(self, method_name, *args):
        """Call a remote method by name with provided arguments"""
        if not hasattr(self.proxy, method_name):
            raise AttributeError(f"Remote server has no method named '{method_name}'")
        
        method = getattr(self.proxy, method_name)
        try:
            result = method(*args)
            return result
        except xmlrpc.client.Fault as err:
            print(f"A fault occurred: {err.faultCode} {err.faultString}")
            raise
        except xmlrpc.client.ProtocolError as err:
            print(f"Protocol error: {err.url} {err.errcode} {err.errmsg}")
            raise
        except Exception as err:
            print(f"Unexpected error: {err}")
            raise
    
    def close(self):
        """Close the connection to the server"""
        if hasattr(self.proxy, '_ServerProxy__close'):
            self.proxy._ServerProxy__close()

# Example usage for client:
if __name__ == "__main__":
    # Create client instance
    client = RPCClient("http://localhost:8000/RPC2")
    
    try:
        # Call remote methods
        result1 = client.call("add", 10, 20)
        print(f"add(10, 20) = {result1}")
        
        result2 = client.call("subtract", 30, 15)
        print(f"subtract(30, 15) = {result2}")
        
        server_info = client.call("get_server_info")
        print(f"Server info: {server_info}")
    finally:
        # Close connection when done
        client.close()