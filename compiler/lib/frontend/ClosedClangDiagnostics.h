#pragma once

#include <clang/Basic/Diagnostic.h>
#include <clang/Basic/DiagnosticOptions.h>
#include <clang/Frontend/TextDiagnosticPrinter.h>
#include <llvm/Support/raw_ostream.h>
#include <string>

namespace matcore::mdslc::frontend::detail {

// Render while Clang still owns the source manager, language and preprocessor.
// This is diagnostic text, never a source identity for admission or replay.
class ClosedClangDiagnostics final : public clang::DiagnosticConsumer {
public:
  ClosedClangDiagnostics() : stream_(text_), printer_(stream_, options_) {
    options_.ShowPresumedLoc = false; // Do not honor #line in a location prefix.
    options_.ShowLineNumbers = false; // Clang 21's snippet gutter uses presumed lines.
    options_.AbsolutePath = false;    // No extra physical lookups on a frozen VFS.
    options_.ShowColors = false;
  }

  void BeginSourceFile(const clang::LangOptions &language,
                       const clang::Preprocessor *preprocessor) override {
    error_group_ = false;
    printer_.BeginSourceFile(language, preprocessor);
  }
  void EndSourceFile() override {
    printer_.EndSourceFile();
    error_group_ = false;
  }
  void finish() override { printer_.finish(); }

  void HandleDiagnostic(clang::DiagnosticsEngine::Level level,
                        const clang::Diagnostic &diagnostic) override {
    // Even diagnostics we do not display must retain their normal Clang counts.
    clang::DiagnosticConsumer::HandleDiagnostic(level, diagnostic);
    if (level != clang::DiagnosticsEngine::Note) {
      error_group_ = level >= clang::DiagnosticsEngine::Error;
      if (error_group_) failed_ = true;
    }
    if (error_group_) printer_.HandleDiagnostic(level, diagnostic);
  }

  bool failed() const { return failed_; }
  const std::string &text() const { return text_; }

private:
  std::string text_;
  llvm::raw_string_ostream stream_;
  clang::DiagnosticOptions options_;
  clang::TextDiagnosticPrinter printer_;
  bool error_group_ = false;
  bool failed_ = false;
};

} // namespace matcore::mdslc::frontend::detail
