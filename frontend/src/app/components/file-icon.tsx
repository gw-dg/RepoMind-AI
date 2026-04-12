import { FileCode, FileText, Settings, Lock, Image } from "lucide-react";
import {
  PythonOriginal,
  JavascriptOriginal,
  TypescriptOriginal,
  JavaOriginal,
  GoOriginal,
  RustOriginal,
  CplusplusOriginal,
  CsharpOriginal,
  RubyOriginal,
  PhpOriginal,
  KotlinOriginal,
  ScalaOriginal,
  SwiftOriginal,
  BashOriginal,
  Html5Original,
  Css3Original,
  JsonOriginal,
  YamlOriginal,
  MarkdownOriginal,
  DockerOriginal,
  GitOriginal,
  NpmOriginal,
  SqliteOriginal,
} from "devicons-react";

const ICON_SIZE = 16;

// Extension → devicon component
const EXT_ICON_MAP: Record<string, React.ComponentType<{ size?: number }>> = {
  ".py": PythonOriginal,
  ".pyw": PythonOriginal,
  ".pyi": PythonOriginal,
  ".js": JavascriptOriginal,
  ".mjs": JavascriptOriginal,
  ".cjs": JavascriptOriginal,
  ".jsx": JavascriptOriginal,
  ".ts": TypescriptOriginal,
  ".tsx": TypescriptOriginal,
  ".mts": TypescriptOriginal,
  ".java": JavaOriginal,
  ".go": GoOriginal,
  ".rs": RustOriginal,
  ".c": CplusplusOriginal,
  ".h": CplusplusOriginal,
  ".cpp": CplusplusOriginal,
  ".cxx": CplusplusOriginal,
  ".cc": CplusplusOriginal,
  ".hpp": CplusplusOriginal,
  ".cs": CsharpOriginal,
  ".rb": RubyOriginal,
  ".php": PhpOriginal,
  ".kt": KotlinOriginal,
  ".kts": KotlinOriginal,
  ".scala": ScalaOriginal,
  ".swift": SwiftOriginal,
  ".sh": BashOriginal,
  ".bash": BashOriginal,
  ".zsh": BashOriginal,
  ".html": Html5Original,
  ".htm": Html5Original,
  ".css": Css3Original,
  ".scss": Css3Original,
  ".sass": Css3Original,
  ".json": JsonOriginal,
  ".yaml": YamlOriginal,
  ".yml": YamlOriginal,
  ".md": MarkdownOriginal,
  ".markdown": MarkdownOriginal,
  ".sql": SqliteOriginal,
};

// Special filenames
const NAME_ICON_MAP: Record<string, React.ComponentType<{ size?: number }>> = {
  "dockerfile": DockerOriginal,
  "docker-compose.yml": DockerOriginal,
  "docker-compose.yaml": DockerOriginal,
  ".dockerignore": DockerOriginal,
  ".gitignore": GitOriginal,
  ".gitattributes": GitOriginal,
  ".gitmodules": GitOriginal,
  "package.json": NpmOriginal,
  "package-lock.json": NpmOriginal,
  ".npmrc": NpmOriginal,
};

// Lock files and config files get special lucide icons
const SPECIAL_PATTERNS: { test: (name: string) => boolean; icon: React.ReactNode }[] = [
  { test: (n) => n.endsWith(".lock"), icon: <Lock className="w-4 h-4 text-yellow-600" /> },
  { test: (n) => n.endsWith(".toml"), icon: <Settings className="w-4 h-4 text-zinc-500" /> },
  { test: (n) => n.endsWith(".ini") || n.endsWith(".cfg") || n.endsWith(".conf"), icon: <Settings className="w-4 h-4 text-zinc-500" /> },
  { test: (n) => n.endsWith(".env") || n.startsWith(".env"), icon: <Settings className="w-4 h-4 text-green-600" /> },
  { test: (n) => /\.(png|jpg|jpeg|gif|svg|ico|webp|bmp)$/i.test(n), icon: <Image className="w-4 h-4 text-purple-500" /> },
  { test: (n) => n.endsWith(".txt") || n.endsWith(".rst"), icon: <FileText className="w-4 h-4 text-zinc-500" /> },
];

interface FileIconProps {
  fileName: string;
}

export function FileIcon({ fileName }: FileIconProps) {
  const lowerName = fileName.toLowerCase();

  // Check special filenames first
  const NameIcon = NAME_ICON_MAP[lowerName];
  if (NameIcon) return <NameIcon size={ICON_SIZE} />;

  // Check extension
  const ext = "." + lowerName.split(".").pop();
  const ExtIcon = EXT_ICON_MAP[ext];
  if (ExtIcon) return <ExtIcon size={ICON_SIZE} />;

  // Check special patterns
  for (const { test, icon } of SPECIAL_PATTERNS) {
    if (test(lowerName)) return <>{icon}</>;
  }

  // Default
  return <FileCode className="w-4 h-4 text-zinc-500" />;
}
