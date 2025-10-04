import ast
import os
from typing import List, Dict, Any
from dataclasses import dataclass

@dataclass
class CodeChunk:
    content: str
    file_path: str
    start_line: int
    end_line: int
    function_name: str
    class_name: str
    chunk_type: str  # 'function', 'class', 'module'
    imports: List[str]
    metadata: Dict[str, Any]

class PythonCodeParser:
    def __init__(self):
        self.chunks = []
    
    def parse_codebase(self, codebase_path: str) -> List[CodeChunk]:
        """Parse entire codebase and extract meaningful chunks"""
        chunks = []
        
        for root, dirs, files in os.walk(codebase_path):
            # Skip common non-relevant directories
            # To this (add 'venv'):
            dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ['__pycache__', 'node_modules', 'venv']]
            for file in files:
                if file.endswith('.py'):
                    file_path = os.path.join(root, file)
                    file_chunks = self._parse_file(file_path)
                    chunks.extend(file_chunks)
        
        return chunks
    
    def _parse_file(self, file_path: str) -> List[CodeChunk]:
        """Parse a single Python file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            tree = ast.parse(content)
            chunks = []
            lines = content.split('\n')
            
            # Extract imports at file level
            imports = self._extract_imports(tree)
            
            # Parse classes and functions
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    chunk = self._create_function_chunk(node, lines, file_path, imports)
                    if chunk:
                        chunks.append(chunk)
                elif isinstance(node, ast.ClassDef):
                    chunk = self._create_class_chunk(node, lines, file_path, imports)
                    if chunk:
                        chunks.append(chunk)
            
            # If file has module-level code, create a module chunk
            module_chunk = self._create_module_chunk(content, file_path, imports)
            if module_chunk:
                chunks.append(module_chunk)
            
            return chunks
            
        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            return []
    
    def _extract_imports(self, tree: ast.AST) -> List[str]:
        """Extract all imports from the AST"""
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(f"import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for alias in node.names:
                    imports.append(f"from {module} import {alias.name}")
        return imports
    
    def _create_function_chunk(self, node: ast.FunctionDef, lines: List[str], 
                             file_path: str, imports: List[str]) -> CodeChunk:
        """Create chunk for a function"""
        start_line = node.lineno
        end_line = node.end_lineno or start_line
        
        # Get function content with some context
        function_lines = lines[start_line-1:end_line]
        content = '\n'.join(function_lines)
        
        # Add docstring and type hints context
        docstring = ast.get_docstring(node) or ""
        
        # Create enriched content with context
        enriched_content = f"# File: {file_path}\n"
        enriched_content += f"# Function: {node.name}\n"
        if imports:
            enriched_content += "# Relevant imports:\n" + '\n'.join(f"# {imp}" for imp in imports[:5]) + "\n"
        enriched_content += f"\n{content}"
        
        return CodeChunk(
            content=enriched_content,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            function_name=node.name,
            class_name="",
            chunk_type="function",
            imports=imports,
            metadata={
                "docstring": docstring,
                "args": [arg.arg for arg in node.args.args],
                "returns": ast.unparse(node.returns) if node.returns else None
            }
        )
    
    def _create_class_chunk(self, node: ast.ClassDef, lines: List[str], 
                          file_path: str, imports: List[str]) -> CodeChunk:
        """Create chunk for a class"""
        start_line = node.lineno
        end_line = node.end_lineno or start_line
        
        # Get class content
        class_lines = lines[start_line-1:end_line]
        content = '\n'.join(class_lines)
        
        docstring = ast.get_docstring(node) or ""
        methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
        
        enriched_content = f"# File: {file_path}\n"
        enriched_content += f"# Class: {node.name}\n"
        if imports:
            enriched_content += "# Relevant imports:\n" + '\n'.join(f"# {imp}" for imp in imports[:5]) + "\n"
        enriched_content += f"\n{content}"
        
        return CodeChunk(
            content=enriched_content,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            function_name="",
            class_name=node.name,
            chunk_type="class",
            imports=imports,
            metadata={
                "docstring": docstring,
                "methods": methods,
                "bases": [ast.unparse(base) for base in node.bases]
            }
        )
    
    def _create_module_chunk(self, content: str, file_path: str, imports: List[str]) -> CodeChunk:
        """Create a chunk for module-level code and overview"""
        lines = content.split('\n')
        
        # Extract module docstring if exists
        try:
            tree = ast.parse(content)
            module_docstring = ast.get_docstring(tree) or ""
        except:
            module_docstring = ""
        
        # Create module overview
        overview = f"# File: {file_path}\n"
        overview += f"# Module Overview\n"
        if module_docstring:
            overview += f'"""{module_docstring}"""\n'
        if imports:
            overview += "# Imports:\n" + '\n'.join(imports) + "\n"
        
        # Add first 20 lines for context
        overview += "\n# Module content preview:\n"
        overview += '\n'.join(lines[:20])
        if len(lines) > 20:
            overview += f"\n# ... ({len(lines)-20} more lines)"
        
        return CodeChunk(
            content=overview,
            file_path=file_path,
            start_line=1,
            end_line=len(lines),
            function_name="",
            class_name="",
            chunk_type="module",
            imports=imports,
            metadata={
                "module_docstring": module_docstring,
                "total_lines": len(lines)
            }
        )