# RPC SERVER
import xmlrpc.server
import socketserver

class RPCServer:
    class RequestHandler(xmlrpc.server.SimpleXMLRPCRequestHandler):
        rpc_paths = ('/RPC2',)

    def __init__(self, host='localhost', port=8000):
        self.host = host
        self.port = port
        
        # Create server with XML-RPC functionality
        self.server = xmlrpc.server.SimpleXMLRPCServer(
            (self.host, self.port),
            requestHandler=self.RequestHandler,
            allow_none=True,
            logRequests=True
        )
        
        self.server.allow_reuse_address = True
        
    def register_function(self, function, name=None):
        """Register a function to be exposed via RPC"""
        self.server.register_function(function, name)
        
    def start(self):
        """Start the server"""
        print(f"Starting RPC server on {self.host}:{self.port}...")
        try:
            self.server.serve_forever()
        except KeyboardInterrupt:
            print("Shutting down server...")
        finally:
            self.server.server_close()
            print("Server shut down")

# Example usage for server:
if __name__ == "__main__":
    # Create server instance
    server = RPCServer(host='localhost', port=8000)
    
    # Define some functions to expose via RPC
    def add(a, b):
        return a + b
    
    def subtract(a, b):
        return a - b
    
    def get_server_info():
        return {"status": "running", "version": "1.0"}
    
    # Register functions
    server.register_function(add)
    server.register_function(subtract)
    server.register_function(get_server_info)
    
    # Start server
    server.start()