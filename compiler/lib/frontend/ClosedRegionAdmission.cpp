#include "ClosedRegionAdmissionInternal.h"
#include "ClosedClangDiagnostics.h"
#include "ExperimentalRegionHeaders.inc"

#define MDSLC_INTERNAL_EMBED_CLOSED_REGION_FIXTURE
#include "../../tests/closed_region/fixture_language.h"
#undef MDSLC_INTERNAL_EMBED_CLOSED_REGION_FIXTURE

#include <clang/AST/ASTContext.h>
#include <clang/AST/Attr.h>
#include <clang/AST/DeclCXX.h>
#include <clang/AST/DeclTemplate.h>
#include <clang/AST/DynamicRecursiveASTVisitor.h>
#include <clang/AST/ExprCXX.h>
#include <clang/AST/Mangle.h>
#include <clang/AST/StmtCXX.h>
#include <clang/AST/TypeLoc.h>
#include <clang/Basic/FileManager.h>
#include <clang/Basic/SourceManager.h>
#include <clang/Basic/Version.h>
#include <clang/Frontend/ASTUnit.h>
#include <clang/Lex/Lexer.h>
#include <clang/Tooling/Tooling.h>
#include <llvm/ADT/SmallString.h>
#include <llvm/ADT/StringExtras.h>
#include <llvm/Support/SHA256.h>
#include <llvm/Support/Path.h>
#include <llvm/Support/VirtualFileSystem.h>

#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
#include <algorithm>

namespace matcore::mdslc::frontend {
namespace {
namespace cr = closed_region;
constexpr const char *input_path = "/__mdsl_private__/input.cpp";
constexpr const char *header_path = "/__mdsl_private__/fixture.h";
constexpr const char *region_annotation = "mdsl.private.closed_region.v1";

std::string digest(const std::string &bytes) {
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(bytes)), true);
}

bool hasPreprocessing(const std::string &source) {
  clang::LangOptions language;
  language.CPlusPlus = true;
  language.CPlusPlus11 = true;
  language.CPlusPlus20 = true;
  language.Digraphs = true;
  clang::Lexer lexer(clang::SourceLocation::getFromRawEncoding(1), language,
                     source.data(), source.data(), source.data() + source.size());
  clang::Token token;
  do {
    lexer.LexFromRawLexer(token);
    if (token.isOneOf(clang::tok::hash, clang::tok::hashhash) || token.needsCleaning())
      return true;
    if (token.is(clang::tok::raw_identifier) &&
        (token.getRawIdentifier() == "_Pragma" || token.getRawIdentifier() == "__pragma"))
      return true;
  } while (!token.is(clang::tok::eof));
  return false;
}

enum class BindingKind { Value, Storage, Shape };
struct Binding {
  BindingKind kind = BindingKind::Value;
  cr::Id id = 0;
  cr::Dimension dimension;
};
using Environment = std::map<const clang::ValueDecl *, Binding>;

// A named step is not a reusable host function. Check the entire translation
// unit, including unused definitions and instantiated templates, before the
// independent LLVM retirement check. The only allowed references are the
// exact AST nodes that bound admitted iterate operands.
class StepUses final : public clang::ConstDynamicRecursiveASTVisitor {
public:
  std::set<const clang::FunctionDecl *> definitions;
  std::set<const clang::DeclRefExpr *> operands;
  std::set<std::string> symbols;
  clang::SourceLocation escape;
  StepUses() {
    ShouldVisitTemplateInstantiations = true;
    // An ordinary host lambda may resolve a dependent call only in the
    // instantiated operator() of its implicit closure class.
    ShouldVisitImplicitCode = true;
  }

  // A source alias need not survive CodeGen as an LLVM use (e.g. weakref).
  bool VisitDecl(const clang::Decl *decl) override {
    const auto targets = [&](llvm::StringRef symbol) {
      symbol.consume_front("\1");
      return symbols.contains(symbol.split('@').first.str());
    };
    // Source-level imports and direct C-linkage redeclarations can be
    // observable to lookup without ever becoming LLVM references.
    if (const auto *usingDecl = llvm::dyn_cast<clang::UsingDecl>(decl)) {
      for (const auto *shadow : usingDecl->shadows()) {
        const auto *function =
            llvm::dyn_cast<clang::FunctionDecl>(shadow->getTargetDecl()->getUnderlyingDecl());
        if (function && definitions.contains(function->getCanonicalDecl())) {
          escape = usingDecl->getLocation();
          return false;
        }
      }
    }
    if (const auto *name = llvm::dyn_cast<clang::NamedDecl>(decl);
        name && name->getIdentifier() && symbols.contains(name->getName().str())) {
      const auto *function = llvm::dyn_cast<clang::FunctionDecl>(name);
      const auto *variable = llvm::dyn_cast<clang::VarDecl>(name);
      if ((function && function->isExternC()) ||
          (variable && (variable->isExternC() ||
                        (variable->hasExternalFormalLinkage() &&
                         variable->getDeclContext()->getRedeclContext()->isTranslationUnit())))) {
        escape = name->getLocation();
        return false;
      }
    }
    for (const auto *attr : decl->attrs()) {
      const auto *alias = llvm::dyn_cast<clang::AliasAttr>(attr);
      const auto *weak = llvm::dyn_cast<clang::WeakRefAttr>(attr);
      const auto *resolver = llvm::dyn_cast<clang::IFuncAttr>(attr);
      const auto *label = llvm::dyn_cast<clang::AsmLabelAttr>(attr);
      if ((alias && targets(alias->getAliasee())) || (weak && targets(weak->getAliasee())) ||
          (resolver && targets(resolver->getResolver())) || (label && targets(label->getLabel()))) {
        escape = attr->getLocation();
        return false;
      }
    }
    return true;
  }
  bool VisitDeclRefExpr(const clang::DeclRefExpr *ref) override {
    const auto *function = llvm::dyn_cast<clang::FunctionDecl>(ref->getDecl());
    if (!function || !definitions.contains(function->getCanonicalDecl()) ||
        operands.contains(ref)) return true;
    escape = ref->getExprLoc();
    return false;
  }
  bool VisitUnresolvedLookupExpr(const clang::UnresolvedLookupExpr *lookup) override {
    for (const auto *decl : lookup->decls()) {
      const auto *function = llvm::dyn_cast<clang::FunctionDecl>(decl->getUnderlyingDecl());
      if (function && definitions.contains(function->getCanonicalDecl())) {
        escape = lookup->getExprLoc();
        return false;
      }
    }
    return true;
  }
};

// This is AST-to-semantics lowering, not an evaluator. It never runs a body,
// constructs a user object, substitutes a template, or chooses a shape-if arm.
class Admission {
  enum class Scope { Entry, Nested, Helper, ScalarStep, WholeStateStep };
  static bool isStep(Scope scope) {
    return scope == Scope::ScalarStep || scope == Scope::WholeStateStep;
  }

public:
  Admission(clang::ASTContext &context, const clang::Decl *anchor,
            const std::string &selected, cr::Program &program,
            const detail::ClosedRegionASTPolicy &policy, std::string &error,
            ClosedRegionEntryBinding *entry_binding)
      : context_(context), anchor_(anchor), policy_(policy),
        sources_(context_.getSourceManager()),
        selected_(selected), program_(program), error_(error),
        entry_binding_(entry_binding) {}

  // Shared by region admission and ordinary --program consumers. Discovery
  // checks the whole owned declaration set, never arbitrary host bodies.
  bool authenticateDeclarations() {
    if (!anchor_ || policy_.owned_header.isInvalid())
      return reject({}, "inspection requires a fresh source AST with top-level declarations");
    // Decl's out-of-line query retrieves the same complete translation unit,
    // including the injected header. ASTContext's inline TU getter would
    // instantiate lazy redeclaration allocation in the instrumented caller.
    for (const auto &event : policy_.events)
      if ((inHeader(sources_.getExpansionLoc(event.range.getBegin())) ||
           (policy_.experimental && inOwnedStorage(sources_.getExpansionLoc(event.range.getBegin())))) &&
          (!policy_.experimental || event.description.starts_with("macro expansion ")))
        return reject(event.range.getBegin(),
                      "preprocessing altered the compiler-owned declaration buffer");
    discover(anchor_->getTranslationUnitDecl());
    if (!error_.empty()) return false;
    // A loaded file need not have contributed declarations (include guards).
    // The owned storage buffer must have supplied its own namespace-level body.
    if (policy_.experimental && !has_storage_status_)
      return reject(result_type_ ? result_type_->getLocation() : clang::SourceLocation{},
                    "canonical storage declaration set is incomplete");
    if (!value_type_ || !storage_type_ || !numerics_type_ ||
        ops_.size() != (policy_.experimental ? 44 : 6) ||
        (policy_.experimental && (!result_type_ || !view_template_ || !value_template_ ||
                                  !orientation_type_ || !predicate_type_)))
      return reject({}, "tool-owned declaration set is incomplete");
    return true;
  }

  bool run() {
    active_file_ = sources_.getMainFileID();
    if (!sourceFile(active_file_) || !authenticateDeclarations()) return false;
    if (entries_.size() != 1 || selected_declarations_.size() != 1)
      return reject({}, "select exactly one non-overloaded region definition");
    const clang::FunctionDecl *entry = *entries_.begin();
    if (!validateFunction(entry, Scope::Entry)) return false;
    if (policy_.experimental && !bindEntry(entry)) return false;
    cr::Region region;
    region.name = selected_;
    region.site = site(entry->getSourceRange());
    Environment environment;
    std::uint64_t index = 0;
    for (const clang::ParmVarDecl *parameter : entry->parameters()) {
      if (!validateParameter(parameter)) return false;
      Binding binding;
      if (storageType(parameter->getType())) {
        binding.kind = BindingKind::Storage;
        binding.id = next_resource_++;
        region.resources.push_back(
            {binding.id, parameter->getNameAsString(), index,
             cr::ValueType::tensor(cr::ElementType::F32, *storageRank(parameter->getType()))});
      } else if (scalarType(parameter->getType())) {
        binding.kind = BindingKind::Value;
        binding.id = next_value_++;
        region.scalar_parameters.push_back({binding.id, parameter->getNameAsString(), index});
      } else if (isShape(parameter->getType())) {
        binding.kind = BindingKind::Shape;
        binding.dimension.kind = cr::Dimension::Kind::ShapeParameter;
        binding.dimension.reference = next_shape_++;
        region.shape_parameters.push_back({binding.dimension.reference,
                                           parameter->getNameAsString(), index});
      } else {
        return reject(parameter->getLocation(),
                      "region parameters must be admitted storage, shape or f32 scalar values");
      }
      environment[parameter] = binding;
      ++index;
    }
    Binding ignored;
    if (!body(entry, environment, region.body, false, ignored) || !error_.empty())
      return false;
    if (!steps_.definitions.empty() && !steps_.TraverseDecl(anchor_->getTranslationUnitDecl()))
      return reject(steps_.escape, "iterate step reference escapes the admitted iterate operands");
    program_.regions.push_back(std::move(region));
    return normalizeSourceFiles();
  }

private:
  bool inMain(clang::SourceLocation location) const {
    return location.isValid() && !location.isMacroID() &&
           sources_.getFileID(location) == sources_.getMainFileID();
  }
  bool inFile(clang::SourceLocation location, clang::FileID owner) const {
    return location.isValid() && !location.isMacroID() && owner.isValid() &&
           sources_.getFileID(location) == owner;
  }
  bool inBody(clang::SourceLocation location) const { return inFile(location, active_file_); }
  cr::Id sourceFile(clang::FileID file) {
    if (file.isInvalid()) { reject({}, "semantic source has no physical file"); return 0; }
    const auto known = source_files_.find(file.getHashValue());
    if (known != source_files_.end()) return known->second;
    const bool main = file == sources_.getMainFileID();
    if (!main && !policy_.experimental) {
      reject({}, "inspection helper must remain main-source-owned"); return 0;
    }
    bool invalid = false;
    const auto bytes = sources_.getBufferData(file, &invalid);
    if (invalid || bytes.empty() || bytes.size() > 16U * 1024U * 1024U) {
      reject({}, "semantic source buffer is missing or excessive"); return 0;
    }
    std::string path = program_.source_identity;
    if (!main) {
      // Use an out-of-line SourceManager query, not presumed #line paths or a
      // new live filesystem lookup. It rejects built-in/scratch buffers.
      const auto filename = sources_.getNonBuiltinFilenameForID(file);
      if (!filename || filename->empty()) {
        reject({}, "helper requires a captured source file, not a virtual buffer"); return 0;
      }
      auto &manager = sources_.getFileManager();
      auto entry = manager.getFileRef(*filename);
      if (!entry) {
        llvm::consumeError(entry.takeError());
        reject({}, "helper source FileEntry was not captured"); return 0;
      }
      llvm::SmallString<256> absolute(entry->getName());
      manager.makeAbsolutePath(absolute);
      if (!llvm::sys::path::is_absolute(absolute) || entry->getSize() < 0 ||
          static_cast<std::uint64_t>(entry->getSize()) != bytes.size()) {
        reject({}, "helper source path or parsed buffer size disagrees with FileEntry"); return 0;
      }
      path = absolute.str().str();
    }
    const auto hash = digest(bytes.str());
    if (main && hash != program_.source_sha256) {
      reject({}, "semantic main buffer disagrees with explicit source identity"); return 0;
    }
    // Multiple inclusions of one FileEntry have DIFFERENT Clang FileIDs.
    // Deduplicate only the semantic file record; never the active body owner.
    for (const auto &record : program_.source_files) {
      if (record.path != path) continue;
      if (record.sha256 != hash || record.byte_size != bytes.size()) {
        reject({}, "one source path has conflicting parsed contents"); return 0;
      }
      source_files_.emplace(file.getHashValue(), record.id);
      return record.id;
    }
    if (program_.source_files.size() >= 4096) {
      reject({}, "semantic source-file budget exceeded"); return 0;
    }
    const cr::Id id = program_.source_files.size() + 1;
    program_.source_files.push_back({id, path, hash, bytes.size()});
    source_files_.emplace(file.getHashValue(), id);
    return id;
  }
  bool normalizeSourceFiles() {
    auto &files = program_.source_files;
    if (files.empty()) return reject({}, "missing semantic source-file table");
    std::sort(files.begin() + 1, files.end(),
              [](const auto &a, const auto &b) { return a.path < b.path; });
    std::vector<cr::Id> remap(files.size() + 1);
    for (std::size_t index = 0; index < files.size(); ++index) {
      remap.at(files[index].id) = index + 1;
      files[index].id = index + 1;
    }
    const auto remap_site = [&](cr::SourceSite &site) {
      if (!site.file_id || site.file_id >= remap.size())
        return reject({}, "source site has no explicit file identity");
      site.file_id = remap[site.file_id];
      return true;
    };
    std::function<bool(std::vector<cr::Operation> &)> remap_body = [&](auto &body) {
      for (auto &op : body) {
        if (!remap_site(op.site)) return false;
        for (auto &call : op.helper_calls) if (!remap_site(call)) return false;
        if (auto &step = op.iteration)
          if (!remap_site(step->site) || !remap_site(step->yield_site) ||
              !remap_body(step->body)) return false;
        if (!remap_body(op.then_body) || !remap_body(op.else_body)) return false;
      }
      return true;
    };
    for (auto &region : program_.regions)
      if (!remap_site(region.site) || !remap_body(region.body)) return false;
    if (entry_binding_) {
      if (!remap_site(entry_binding_->body) || !remap_site(entry_binding_->completion)) return false;
      for (auto &helper : entry_binding_->value_helpers)
        if (!remap_site(helper.body)) return false;
      for (auto &step : entry_binding_->iteration_steps)
        if (!remap_site(step.body)) return false;
    }
    return true;
  }
  bool inHeader(clang::SourceLocation location) const {
    return location.isValid() && !location.isMacroID() &&
           sources_.getFileID(location) == policy_.owned_header;
  }
  bool inOwnedStorage(clang::SourceLocation location) const {
    return location.isValid() && !location.isMacroID() &&
           sources_.getFileID(location) == policy_.owned_storage_header;
  }
  std::string qualifiedName(const clang::NamedDecl *declaration) const {
    clang::PrintingPolicy policy(context_.getLangOpts());
    policy.SuppressInlineNamespace = clang::PrintingPolicy::None;
    std::string result;
    llvm::raw_string_ostream output(result);
    declaration->printQualifiedName(output, policy);
    return result;
  }
  std::string mangle(const clang::FunctionDecl *function) {
    std::unique_ptr<clang::MangleContext> mangler(context_.createMangleContext());
    std::string name;
    llvm::raw_string_ostream output(name);
    if (mangler->shouldMangleDeclName(function)) mangler->mangleName(function, output);
    else output << function->getName();
    return name;
  }
  bool bindEntry(const clang::FunctionDecl *function) {
    if (!entry_binding_) return reject(function->getLocation(), "missing native entry binding sink");
    *entry_binding_ = {};
    entry_binding_->qualified_name = qualifiedName(function);
    entry_binding_->mangled_name = mangle(function);
    entry_binding_->signature_sha256 = digest(function->getType().getCanonicalType().getAsString());
    entry_binding_->body = site(function->getBody()->getSourceRange());
    const clang::DeclContext *parent = function->getDeclContext();
    while (const auto *space = llvm::dyn_cast<clang::NamespaceDecl>(parent)) {
      if (space->isAnonymousNamespace())
        return reject(function->getLocation(), "anonymous-namespace entries are not yet supported");
      entry_binding_->namespaces.push_back({space->getNameAsString(), space->isInline()});
      parent = space->getParent();
    }
    if (!parent->isTranslationUnit())
      return reject(function->getLocation(), "entry requires ordinary namespace linkage");
    std::reverse(entry_binding_->namespaces.begin(), entry_binding_->namespaces.end());
    for (const auto *parameter : function->parameters()) {
      using Kind = ClosedRegionParameterBinding::Kind;
      const auto type = parameter->getType();
      const bool scalar = scalarType(type);
      const auto rank = storageRank(type);
      if (!rank && !scalar && !isShape(type))
        return reject(parameter->getLocation(), "unsupported source ABI parameter type");
      entry_binding_->parameters.push_back({parameter->getNameAsString(),
          isShape(type) ? Kind::Shape : scalar ? Kind::Scalar : isRecord(type, storage_type_) ? Kind::Storage : Kind::TensorView,
          scalar ? cr::ValueType::scalar(cr::ElementType::F32) : cr::ValueType::tensor(cr::ElementType::F32, rank.value_or(2))});
    }
    return error_.empty();
  }
  bool reject(clang::SourceLocation location, const std::string &reason) {
    if (error_.empty()) {
      error_ = program_.source_identity;
      if (location.isValid()) {
        const auto spelling = sources_.getSpellingLoc(location);
        if (sources_.getFileID(spelling) != sources_.getMainFileID())
          if (auto file = sources_.getNonBuiltinFilenameForID(sources_.getFileID(spelling)))
            error_ = file->str();
        error_ += ":" + std::to_string(sources_.getSpellingLineNumber(spelling)) +
                  ":" + std::to_string(sources_.getSpellingColumnNumber(spelling));
      }
      error_ += ": closed-region admission rejected: " + reason;
    }
    return false;
  }
  cr::SourceSite site(clang::SourceRange range, clang::FileID owner = {}) {
    cr::SourceSite result;
    if (owner.isInvalid()) owner = active_file_;
    if (range.getBegin().isInvalid() || range.getEnd().isInvalid() ||
        range.getBegin().isMacroID() || range.getEnd().isMacroID()) {
      reject(range.getBegin(), "macro or missing semantic source range"); return {};
    }
    const auto begin = sources_.getSpellingLoc(range.getBegin());
    const auto end = clang::Lexer::getLocForEndOfToken(
        sources_.getSpellingLoc(range.getEnd()), 0, sources_,
        context_.getLangOpts());
    if (begin.isInvalid() || end.isInvalid() || begin.isMacroID() || end.isMacroID() ||
        sources_.getFileID(begin) != sources_.getFileID(end) ||
        (!inFile(begin, owner) || !inFile(end, owner))) {
      reject(range.getBegin(), "source range does not belong to its admitted physical body");
      return {};
    }
    // Use upstream's out-of-line buffer queries. Inline getFileOffset would
    // instantiate SourceManager's lazy-loaded-source BumpPtrAllocator here;
    // its ASan slow path can interpose on non-ASan prebuilt MLIR fast paths.
    // No sanitizer is disabled, and no line/column parser is duplicated.
    bool invalid_buffer = false, invalid_begin = false, invalid_end = false;
    const auto buffer = sources_.getBufferData(sources_.getFileID(begin), &invalid_buffer);
    const char *begin_data = sources_.getCharacterData(begin, &invalid_begin);
    const char *end_data = sources_.getCharacterData(end, &invalid_end);
    const auto base = reinterpret_cast<std::uintptr_t>(buffer.data());
    const auto first = reinterpret_cast<std::uintptr_t>(begin_data);
    const auto last = reinterpret_cast<std::uintptr_t>(end_data);
    // Integer address checks avoid relational comparison or subtraction of
    // unrelated pointers if an upstream lookup unexpectedly reports a range
    // outside the already authenticated same-FileID buffer.
    if (invalid_buffer || invalid_begin || invalid_end || !buffer.data() ||
        !begin_data || !end_data || first < base || last < first ||
        last - base > buffer.size()) {
      reject(range.getBegin(), "source range escapes the sealed main buffer");
      return {};
    }
    result.offset = first - base;
    result.length = last - first;
    result.line = sources_.getSpellingLineNumber(begin);
    result.column = sources_.getSpellingColumnNumber(begin);
    result.file_id = sourceFile(owner);
    return result;
  }
  bool closedSourceRange(clang::SourceRange range, clang::FileID owner = {}) {
    if (owner.isInvalid()) owner = active_file_;
    if (range.getBegin().isInvalid() || range.getEnd().isInvalid() ||
        range.getBegin().isMacroID() || range.getEnd().isMacroID() ||
        sources_.getFileID(range.getBegin()) != sources_.getFileID(range.getEnd()) ||
        (!inFile(range.getBegin(), owner) || !inFile(range.getEnd(), owner)))
      return reject(range.getBegin(), "closed declaration spelling is not body-source-owned");
    const auto span = site(range, owner);
    if (!error_.empty()) return false;
    const auto file = sources_.getFileID(range.getBegin());
    const auto bytes = sources_.getBufferData(file);
    if (hasPreprocessing(bytes.substr(span.offset, span.length).str()))
      return reject(range.getBegin(), "preprocessing directive or escaped token inside closed source range");
    for (const auto &event : policy_.events) {
      const auto begin = sources_.getExpansionLoc(event.range.getBegin());
      const auto end = sources_.getExpansionLoc(event.range.getEnd());
      if (begin.isInvalid() || end.isInvalid() || sources_.getFileID(begin) != file ||
          sources_.getFileID(end) != file) continue;
      const auto event_span = site({begin, end}, owner);
      if (!error_.empty()) return false;
      if (event_span.offset < span.offset + span.length &&
          span.offset < event_span.offset + event_span.length)
        return reject(begin, "preprocessing inside closed source range: " + event.description);
    }
    return true;
  }
  bool authenticateOwnedFunction(const clang::FunctionDecl *function,
                                 bool primitive = false) {
    const auto owner = sources_.getFileID(function->getLocation());
    const clang::Decl *canonical = function->getCanonicalDecl();
    for (const clang::Decl *raw : canonical->redecls()) {
      const auto *declaration = llvm::dyn_cast<clang::FunctionDecl>(raw);
      if (!declaration || declaration->getLocation().isMacroID() ||
          sources_.getFileID(declaration->getLocation()) != owner)
        return reject(raw->getLocation(), "canonical ownership/function redeclaration is untrusted");
      for (const auto *attribute : declaration->attrs()) {
        const auto *annotation = llvm::dyn_cast<clang::AnnotateAttr>(attribute);
        if (!(primitive && annotation && inHeader(annotation->getLocation()) &&
              annotation->getAnnotation() == "matcore.experimental." +
                  function->getNameAsString() + ".v1"))
          return reject(declaration->getLocation(), "canonical function/member attribute is untrusted");
      }
      for (const auto *parameter : declaration->parameters())
        if (parameter->hasAttrs())
          return reject(parameter->getLocation(), "canonical function/member parameter attributes are untrusted");
      if (declaration->doesThisDeclarationHaveABody()) {
        const auto *body = declaration->getBody();
        if (!body || body->getBeginLoc().isMacroID() || body->getEndLoc().isMacroID() ||
            sources_.getFileID(body->getBeginLoc()) != owner ||
            sources_.getFileID(body->getEndLoc()) != owner)
          return reject(declaration->getLocation(), "canonical function/member body is untrusted");
      }
    }
    return true;
  }
  bool authenticateOwnedTag(const clang::TagDecl *tag) {
    const auto owner = sources_.getFileID(tag->getLocation());
    const clang::Decl *canonical = tag->getCanonicalDecl();
    for (const clang::Decl *declaration : canonical->redecls())
      if (declaration->getLocation().isMacroID() ||
          sources_.getFileID(declaration->getLocation()) != owner)
        return reject(declaration->getLocation(),
                      "canonical record/enum redeclaration or opaque definition is untrusted");
    return true;
  }
  void discover(const clang::DeclContext *context, bool collect_entries = true) {
    const std::string prefix = policy_.experimental ? "matcore::mdsl::" : "mdsl_probe::";
    for (const clang::Decl *declaration : context->decls()) {
      if (const auto *space = llvm::dyn_cast<clang::NamespaceDecl>(declaration)) {
        discover(space, collect_entries);
      } else if (const auto *linkage = llvm::dyn_cast<clang::LinkageSpecDecl>(declaration)) {
        // C++ linkage is transparent for header ownership. This is not a new
        // language form for selected definitions or a C-linkage admission.
        if (policy_.experimental && linkage->getLanguage() == clang::LinkageSpecLanguageIDs::CXX)
          discover(linkage, false);
      } else if (const auto *primary = llvm::dyn_cast<clang::FunctionTemplateDecl>(declaration)) {
        if (!policy_.experimental || !inHeader(primary->getLocation())) continue;
        // Only a specialization of this exact, annotated declaration may be
        // interpreted as a ranked primitive. Templates in user code retain
        // the separate closed helper-body admission path.
        const clang::Decl *canonical = primary->getCanonicalDecl();
        for (const auto *redecl : canonical->redecls())
          if (!inHeader(redecl->getLocation()) || redecl->hasAttrs()) {
            reject(redecl->getLocation(), "untrusted primitive template redeclaration");
            return;
          }
        const auto *pattern = primary->getTemplatedDecl();
        const auto name = pattern->getNameAsString();
        if (!authenticateOwnedFunction(pattern, true) || !authenticateOperation(pattern, name))
          return;
        ops_[pattern->getCanonicalDecl()] = name;
      } else if (const auto *primary = llvm::dyn_cast<clang::ClassTemplateDecl>(declaration)) {
        if (!policy_.experimental || !inHeader(primary->getLocation())) continue;
        const auto name = primary->getQualifiedNameAsString();
        if (name != prefix + "tensor_view" && name != prefix + "tensor_value") continue;
        const clang::Decl *canonical = primary->getCanonicalDecl();
        for (const auto *redeclaration : canonical->redecls())
          if (!inHeader(redeclaration->getLocation()) || redeclaration->hasAttrs()) {
            reject(redeclaration->getLocation(), "untrusted ranked template redeclaration");
            return;
          }
        auto *pattern = primary->getTemplatedDecl();
        if (!authenticateOwnedTag(pattern) || pattern->hasAttrs()) {
          reject(pattern->getLocation(), "untrusted ranked template definition");
          return;
        }
        for (const auto *member : pattern->decls()) {
          if (member->hasAttrs()) {
            reject(member->getLocation(), "untrusted ranked template member attribute");
            return;
          }
          if (auto *method = llvm::dyn_cast<clang::FunctionDecl>(member))
            if (!authenticateOwnedFunction(method)) return;
        }
        (name == prefix + "tensor_view" ? view_template_ : value_template_) = primary->getCanonicalDecl();
      } else if (const auto *record =
                     llvm::dyn_cast<clang::CXXRecordDecl>(declaration)) {
        if (policy_.experimental &&
            (inHeader(record->getLocation()) || inOwnedStorage(record->getLocation()))) {
          if (!authenticateOwnedTag(record)) return;
          if (inOwnedStorage(record->getLocation()) && record->isThisDeclarationADefinition() &&
              record->getQualifiedNameAsString() == "matcore::mdslc::runtime::closed_host_v1::Status")
            has_storage_status_ = true;
          for (const auto *attribute : record->attrs())
            if (!(llvm::isa<clang::WarnUnusedResultAttr>(attribute) &&
                  record->getQualifiedNameAsString() == "matcore::mdsl::Result" &&
                  inHeader(attribute->getLocation()))) {
              reject(record->getLocation(), "ambient attributes cannot alter canonical record contract");
              return;
            }
          // A pragma can target members without attributing their record.
          // In particular a forged noreturn/calling convention on an owning
          // destructor changes ordinary host semantics despite identical layout.
          for (const auto *member : record->decls()) {
            if (member->hasAttrs()) {
              reject(member->getLocation(), "ambient attributes cannot alter canonical member contract");
              return;
            }
            if (const auto *method = llvm::dyn_cast<clang::FunctionDecl>(member))
              if (!authenticateOwnedFunction(method)) return;
          }
        }
        if (!inHeader(record->getLocation()) || !record->isThisDeclarationADefinition())
          continue;
        const std::string name = record->getQualifiedNameAsString();
        if (name == prefix + "Value") value_type_ = record->getCanonicalDecl();
        if (name == prefix + "Storage") storage_type_ = record->getCanonicalDecl();
        if (policy_.experimental && name == prefix + "Result")
          result_type_ = record->getCanonicalDecl();
      } else if (const auto *enumeration =
                     llvm::dyn_cast<clang::EnumDecl>(declaration)) {
        if (policy_.experimental &&
            (inHeader(enumeration->getLocation()) || inOwnedStorage(enumeration->getLocation()))) {
          if (!authenticateOwnedTag(enumeration)) return;
          if (enumeration->hasAttrs()) {
            reject(enumeration->getLocation(), "ambient attributes cannot alter canonical enum contract");
            return;
          }
        }
        if (inHeader(enumeration->getLocation()) &&
            enumeration->getQualifiedNameAsString() == prefix + "Numerics")
          numerics_type_ = enumeration->getCanonicalDecl();
        if (inHeader(enumeration->getLocation()) &&
            enumeration->getQualifiedNameAsString() == prefix + "Orientation")
          orientation_type_ = enumeration->getCanonicalDecl();
        if (inHeader(enumeration->getLocation()) &&
            enumeration->getQualifiedNameAsString() == prefix + "Predicate")
          predicate_type_ = enumeration->getCanonicalDecl();
      } else if (const auto *function =
                     llvm::dyn_cast<clang::FunctionDecl>(declaration)) {
        if (policy_.experimental &&
            (inHeader(function->getLocation()) || inOwnedStorage(function->getLocation())) &&
            !authenticateOwnedFunction(function, inHeader(function->getLocation())))
          return;
        if (inHeader(function->getLocation())) {
          const std::string name = function->getNameAsString();
          if (name == "read" || name == "gemm" || name == "publish" ||
              name == "observe" || name == "rows" || name == "cols" ||
              (policy_.experimental && (name == "complete" || name == "gemv" || name == "extent" ||
                                        name == "dot" || name == "mul" || name == "add" || name == "sum" ||
                                        name == "iterate" ||
                                        name == "sub" || name == "div" || name == "sqrt" || name == "exp")))
            ops_[function->getCanonicalDecl()] = name;
        }
        if (collect_entries && !selected_.empty() && inMain(function->getLocation()) &&
            qualifiedName(function) == selected_) {
          selected_declarations_.insert(function->getCanonicalDecl());
          if (function->hasBody()) entries_.insert(function->getDefinition());
        }
      }
    }
  }
  bool isRecord(clang::QualType type,
                const clang::CXXRecordDecl *record) const {
    if (type.isNull() || type.isVolatileQualified() || type->isReferenceType())
      return false;
    const auto *actual = type->getAsCXXRecordDecl();
    return actual && actual->getCanonicalDecl() == record;
  }
  std::optional<unsigned> implicitTensorRank(clang::QualType type, const clang::ClassTemplateDecl *primary) const {
    if (!primary || type.isNull() || type.isVolatileQualified() || type->isReferenceType()) return std::nullopt;
    // Resolve the real definition in pinned Clang. The derived inline query
    // would emit a competing LLVM bump allocator into this instrumented TU.
    const clang::TagDecl *record = type->getAsCXXRecordDecl();
    const auto *spec = llvm::dyn_cast_or_null<clang::ClassTemplateSpecializationDecl>(
        record ? record->getDefinition() : nullptr);
    if (!spec || spec->getSpecializationKind() != clang::TSK_ImplicitInstantiation ||
        spec->getInstantiatedFrom().dyn_cast<clang::ClassTemplateDecl *>() != primary ||
        !inHeader(spec->getLocation()) || spec->hasAttrs() ||
        spec->getTemplateArgs().size() != 2) return std::nullopt;
    const auto *canonical = static_cast<const clang::Decl *>(spec->getCanonicalDecl());
    for (auto *raw : canonical->redecls()) {
      const auto *redecl = llvm::dyn_cast<clang::ClassTemplateSpecializationDecl>(raw);
      if (!redecl || !inHeader(redecl->getLocation()) || redecl->hasAttrs() ||
          redecl->isExplicitInstantiationOrSpecialization()) return std::nullopt;
    }
    const auto &element = spec->getTemplateArgs()[0], &rank = spec->getTemplateArgs()[1];
    if (element.getKind() != clang::TemplateArgument::Type ||
        !context_.hasSameType(element.getAsType(), context_.FloatTy) ||
        rank.getKind() != clang::TemplateArgument::Integral) return std::nullopt;
    const auto &n = rank.getAsIntegral();
    // The rank-two descriptor is another spelling for matrix storage at
    // the semantic boundary. Only Value represents its immutable result.
    if (n == 0 || n.ugt(cr::maxDenseRank) || (n == 2 && primary != view_template_)) return std::nullopt;
    return static_cast<unsigned>(n.getZExtValue());
  }
  bool rankZeroView(clang::QualType type) const {
    if (!view_template_ || type.isNull() || type.isVolatileQualified() || type->isReferenceType()) return false;
    // Like vectorType, use the package-owned, out-of-line definition lookup.
    const clang::TagDecl *record = type->getAsCXXRecordDecl();
    const auto *spec = llvm::dyn_cast_or_null<clang::ClassTemplateSpecializationDecl>(
        record ? record->getDefinition() : nullptr);
    // Only the full specialization defined in the physically authenticated header.
    // Its complete redeclaration/member chain is checked in discover().
    if (!spec || !inHeader(spec->getLocation()) || spec->hasAttrs() ||
        spec->getSpecializationKind() != clang::TSK_ExplicitSpecialization ||
        spec->getSpecializedTemplate()->getCanonicalDecl() != view_template_ ||
        spec->getTemplateArgs().size() != 2) return false;
    const auto &element = spec->getTemplateArgs()[0], &rank = spec->getTemplateArgs()[1];
    return element.getKind() == clang::TemplateArgument::Type &&
           context_.hasSameType(element.getAsType(), context_.FloatTy) &&
           rank.getKind() == clang::TemplateArgument::Integral && rank.getAsIntegral() == 0;
  }
  std::optional<unsigned> storageRank(clang::QualType type) const {
    if (isRecord(type, storage_type_)) return 2;
    if (rankZeroView(type)) return 0;
    return implicitTensorRank(type, view_template_);
  }
  bool scalarType(clang::QualType type) const {
    return policy_.experimental && !type.isNull() && !type.isVolatileQualified() &&
           context_.hasSameType(type.getUnqualifiedType(), context_.FloatTy);
  }
  bool storageType(clang::QualType type) const {
    return storageRank(type).has_value();
  }
  std::optional<unsigned> valueRank(clang::QualType type) const {
    if (isRecord(type, value_type_)) return 2;
    return implicitTensorRank(type, value_template_);
  }
  bool valueType(clang::QualType type) const {
    return valueRank(type).has_value();
  }
  bool isShape(clang::QualType type) const {
    return !type.isNull() && !type.isVolatileQualified() &&
           context_.hasSameType(type.getUnqualifiedType(), context_.UnsignedLongLongTy);
  }
  bool admittedType(clang::QualType type) const {
    return valueType(type) || storageType(type) || isShape(type) || scalarType(type);
  }
  bool validateTypeLocation(const clang::TypeSourceInfo *information, clang::FileID owner = {}) {
    if (owner.isInvalid()) owner = active_file_;
    if (!information) return reject({}, "missing source type binding");
    for (clang::TypeLoc location = information->getTypeLoc(); !location.isNull();
         location = location.getNextTypeLoc()) {
      if (!inFile(location.getBeginLoc(), owner) || !inFile(location.getEndLoc(), owner))
        return reject(location.getBeginLoc(), "macro or unowned source type spelling");
      if (!closedSourceRange(location.getSourceRange(), owner)) return false;
      if (!location.getAs<clang::DecltypeTypeLoc>().isNull() ||
          !location.getAs<clang::TypeOfExprTypeLoc>().isNull() ||
          !location.getAs<clang::TypeOfTypeLoc>().isNull() ||
          !location.getAs<clang::AttributedTypeLoc>().isNull())
        return reject(location.getBeginLoc(),
                      "expression-bearing or attributed type spelling is outside the closed grammar");
    }
    // An ordinary alias formed outside the region is staged by Clang. Its
    // resolved type must still be one of the exact canonical admitted types;
    // no type-expression callback is run by this admission implementation.
    return true;
  }
  bool validateParameter(const clang::ParmVarDecl *parameter, bool require_name = true,
                         clang::FileID owner = {}) {
    if (!validateTypeLocation(parameter->getTypeSourceInfo(), owner)) return false;
    if (parameter->hasDefaultArg() || parameter->hasAttrs() ||
        !admittedType(parameter->getType()) ||
        (require_name && parameter->getName().empty()))
      return reject(parameter->getLocation(),
                    "parameters require named, unqualified-effect-free value types; "
                    "references, pointers, attributes and defaults are unsupported");
    return true;
  }
  bool canonicalMarker(const clang::AnnotateAttr *annotation) {
    if (!annotation || annotation->getAnnotation() !=
        (policy_.experimental ? "matcore.experimental.region.v1" : region_annotation)) return false;
    if (inMain(annotation->getLocation())) return closedSourceRange(annotation->getRange());
    if (!policy_.experimental || !annotation->getLocation().isMacroID()) return false;
    const auto expansion = sources_.getExpansionLoc(annotation->getLocation());
    for (const auto &event : policy_.events)
      if (event.description == "macro expansion MATCORE_REGION" &&
          inMain(event.range.getBegin()) && inMain(event.range.getEnd()) &&
          inHeader(event.definition) && event.range.getBegin() == expansion)
        return true;
    return false;
  }
  bool validateFunction(const clang::FunctionDecl *function, Scope scope) {
    const bool entry = scope == Scope::Entry;
    if ((entry && !inMain(function->getLocation())) || !function->hasBody() ||
        llvm::isa<clang::CXXMethodDecl>(function) || function->isVariadic() ||
        function->isDeleted() ||
        function->getDescribedFunctionTemplate())
      return reject(function->getLocation(),
                    "only source-owned free function definitions are admitted");
    const auto owner = sources_.getFileID(function->getBody()->getBeginLoc());
    if (!inFile(function->getLocation(), owner))
      return reject(function->getLocation(), "function definition and body must share a physical source owner");
    if (!sourceFile(owner) ||
        !validateTypeLocation(function->getTypeSourceInfo(), owner)) return false;
    unsigned markers = 0;
    // The base Decl iterator delegates lazy chain completion to Clang's
    // virtual implementation. FunctionDecl's inline Redeclarable iterator
    // would instantiate an incompatible instrumented upstream allocator here.
    const clang::Decl *canonical_declaration = function->getCanonicalDecl();
    for (const clang::Decl *raw_declaration : canonical_declaration->redecls()) {
      const auto *declaration = llvm::dyn_cast<clang::FunctionDecl>(raw_declaration);
      if (!declaration)
        return reject(function->getLocation(), "unexpected non-function redeclaration");
      if (isStep(scope) && declaration != function)
        return reject(declaration->getLocation(), "iterate step redeclarations are not admitted");
      const bool header_prototype = policy_.experimental && entry &&
          !inMain(declaration->getLocation()) && !declaration->doesThisDeclarationHaveABody();
      if (entry && !inMain(declaration->getLocation()) && !header_prototype)
        return reject(declaration->getLocation(), "helper or region redeclaration is not source-owned");
      auto declaration_owner = sources_.getFileID(declaration->getLocation());
      if (!redeclarationOwner(declaration, function, entry, declaration_owner)) return false;
      if (!sourceFile(declaration_owner) ||
          !closedSourceRange(declaration->getSourceRange(), declaration_owner) ||
          !validateTypeLocation(declaration->getTypeSourceInfo(), declaration_owner)) return false;
      const auto *prototype = declaration->getType()->getAs<clang::FunctionProtoType>();
      if (!prototype || prototype->getCallConv() != clang::CC_C)
        return reject(declaration->getLocation(), "nonstandard calling convention is not admitted");
      for (const clang::Attr *attribute : declaration->attrs()) {
        const auto *annotation = llvm::dyn_cast<clang::AnnotateAttr>(attribute);
        if (entry && !header_prototype && canonicalMarker(annotation)) {
          if (declaration == function) ++markers;
        } else {
          return reject(declaration->getLocation(), "unadmitted function attribute");
        }
      }
      for (const clang::ParmVarDecl *parameter : declaration->parameters()) {
        const bool invariant = scope == Scope::ScalarStep && declaration->getNumParams() == 2 &&
                               parameter == declaration->getParamDecl(1);
        if (!validateParameter(parameter, declaration == function && !invariant, declaration_owner))
          return false;
      }
    }
    const auto *entry_prototype = function->getType()->getAs<clang::FunctionProtoType>();
    if (isStep(scope)) {
      if (!inMain(function->getLocation()) || !function->getIdentifier() ||
          function->getDeclContext() != function->getLexicalDeclContext() ||
          !function->getDeclContext()->isFileContext() || !function->isStatic() ||
          function->getTemplatedKind() != clang::FunctionDecl::TK_NonTemplate ||
          function->isConstexpr() || function->isInlineSpecified() ||
          entry_prototype->getExceptionSpecType() != clang::EST_BasicNoexcept ||
          function->getNumParams() != 2)
        return reject(function->getLocation(),
                      "iterate requires a main-file static noexcept step with two by-value parameters");
      const auto state = function->getParamDecl(0)->getType();
      const auto invariant = function->getParamDecl(1)->getType();
      if (scope == Scope::WholeStateStep) {
        if (!valueType(state) || !isRecord(invariant, value_type_) ||
            !context_.hasSameType(function->getReturnType(), state.getUnqualifiedType()))
          return reject(function->getLocation(), "whole-state iterate requires X step(X, Value) noexcept");
      } else if (!context_.hasSameType(function->getReturnType(), context_.FloatTy) ||
                 !scalarType(state) || !scalarType(invariant)) {
        return reject(function->getLocation(), "pointwise iterate requires float step(float, float) noexcept");
      }
      for (const auto *candidate : function->getDeclContext()->lookup(function->getDeclName()))
        if (candidate != function)
          return reject(function->getLocation(), "iterate step must not be overloaded");
      return true;
    }
    if ((entry && markers != 1) ||
        (entry && (policy_.experimental
          ? !isRecord(function->getReturnType(), result_type_) ||
            function->getReturnType().hasLocalQualifiers() || function->isConstexpr() ||
            entry_prototype->getExceptionSpecType() != clang::EST_BasicNoexcept
          : !function->getReturnType()->isVoidType())) ||
        (!entry && !isRecord(function->getReturnType(), value_type_) &&
         !isShape(function->getReturnType())))
      return reject(function->getLocation(),
                    "region requires its canonical marker/result/noexcept contract; helper "
                    "requires a Value or Shape result");
    for (const clang::ParmVarDecl *parameter : function->parameters())
      if (!validateParameter(parameter, true, owner)) return false;
    return true;
  }
  bool sameTypeSpelling(const clang::TypeSourceInfo *a,
                        const clang::TypeSourceInfo *b) const {
    if (!a || !b) return false;
    auto left = a->getTypeLoc(), right = b->getTypeLoc();
    for (; !left.isNull() && !right.isNull();
         left = left.getNextTypeLoc(), right = right.getNextTypeLoc())
      if (left.getSourceRange() != right.getSourceRange()) return false;
    return left.isNull() && right.isNull();
  }
  bool redeclarationOwner(const clang::FunctionDecl *declaration,
                          const clang::FunctionDecl *definition, bool entry,
                          clang::FileID &owner) {
    const auto lexical_owner = sources_.getFileID(declaration->getBeginLoc());
    if (lexical_owner == owner) return true;
    // Clang can synthesize the canonical explicit-specialization stub with a
    // name in the selected specialization but its entire lexical spelling in
    // the primary template. Authenticate that exact upstream provenance; this
    // is not permission for arbitrary cross-file declaration/body ranges.
    const auto *primary = declaration->getPrimaryTemplate();
    const auto *pattern = primary ? primary->getTemplatedDecl() : nullptr;
    if (entry || !policy_.experimental || !pattern || declaration == definition ||
        declaration != declaration->getCanonicalDecl() ||
        declaration->doesThisDeclarationHaveABody() ||
        declaration->getTemplateSpecializationKind() != clang::TSK_ExplicitSpecialization ||
        declaration->getDefinition() != definition ||
        declaration->getNumTemplateParameterLists() != 0 ||
        !inFile(declaration->getLocation(), sources_.getFileID(definition->getBody()->getBeginLoc())) ||
        !inFile(pattern->getLocation(), lexical_owner) ||
        declaration->getInnerLocStart() != pattern->getInnerLocStart() ||
        declaration->getSourceRange() != pattern->getSourceRange() ||
        declaration->getNumParams() != pattern->getNumParams() ||
        !sameTypeSpelling(declaration->getTypeSourceInfo(), pattern->getTypeSourceInfo()))
      return reject(declaration->getLocation(),
                    "synthesized specialization redeclaration lacks exact primary-template source provenance");
    for (unsigned index = 0; index < declaration->getNumParams(); ++index) {
      const auto *parameter = declaration->getParamDecl(index);
      const auto *original = pattern->getParamDecl(index);
      if (parameter->getLocation() != original->getLocation() ||
          parameter->getSourceRange() != original->getSourceRange() ||
          !sameTypeSpelling(parameter->getTypeSourceInfo(), original->getTypeSourceInfo()))
        return reject(parameter->getLocation(),
                      "synthesized specialization parameter lacks exact primary-template source provenance");
    }
    // Existing closed-range, macro, concrete type and attribute validation now
    // checks this spelling in its captured owner. The selected body is never
    // rebound: helperCall still enters the actual definition's inclusion FileID.
    owner = lexical_owner;
    return true;
  }
  bool authenticateOperation(const clang::FunctionDecl *function,
                             const std::string &name) {
    const clang::Decl *canonical = function->getCanonicalDecl();
    for (const clang::Decl *raw_declaration : canonical->redecls()) {
      const auto *declaration = llvm::dyn_cast<clang::FunctionDecl>(raw_declaration);
      if (!declaration)
        return reject(function->getLocation(), "unexpected non-function primitive redeclaration");
      if (!inHeader(declaration->getLocation()) || declaration->hasBody() ||
          (declaration->getPrimaryTemplate() &&
           declaration->getTemplateSpecializationKind() != clang::TSK_ImplicitInstantiation))
        return reject(declaration->getLocation(),
                      "canonical primitive redeclaration or definition is untrusted");
      unsigned annotations = 0;
      for (const clang::Attr *attribute : declaration->attrs()) {
        const auto *annotation = llvm::dyn_cast<clang::AnnotateAttr>(attribute);
        if (!annotation || !inHeader(annotation->getLocation()) || annotation->getAnnotation() !=
                               (policy_.experimental ? "matcore.experimental." : "mdsl.private.") + name + ".v1")
          return reject(declaration->getLocation(), "untrusted primitive attributes");
        ++annotations;
      }
      if (annotations != 1)
        return reject(declaration->getLocation(), "missing canonical primitive binding");
    }
    return true;
  }
  bool sourceNode(const clang::Stmt *statement) {
    if (++visited_nodes_ > 16384)
      return reject(statement ? statement->getBeginLoc() : clang::SourceLocation(),
                    "bounded admission AST expansion budget exceeded");
    if (!statement || !inBody(statement->getBeginLoc()) ||
        !inBody(statement->getEndLoc()))
      return reject(statement ? statement->getBeginLoc() : clang::SourceLocation(),
                    "macro or AST node outside the admitted physical body is unsupported");
    const clang::FPOptions baseline(context_.getLangOpts());
    if (const auto *expression = llvm::dyn_cast<clang::Expr>(statement))
      if (!(expression->getFPFeaturesInEffect(context_.getLangOpts()) == baseline))
        return reject(statement->getBeginLoc(), "inherited floating-point policy is outside the fixed closed contract");
    if (const auto *compound = llvm::dyn_cast<clang::CompoundStmt>(statement))
      if (!(compound->getStoredFPFeaturesOrDefault().applyOverrides(context_.getLangOpts()) == baseline))
        return reject(statement->getBeginLoc(), "inherited compound floating-point policy is outside the fixed closed contract");
    return true;
  }

  // Only semantic-preserving implicit wrappers are removed. User conversions,
  // arbitrary cast kinds, cleanup nodes and expressions are not ignored.
  const clang::Expr *unwrap(const clang::Expr *expression) {
    while (expression) {
      if (!sourceNode(expression) || expression->getType().isVolatileQualified()) {
        reject(expression->getExprLoc(), "volatile or unowned expression");
        return nullptr;
      }
      if (const auto *parentheses = llvm::dyn_cast<clang::ParenExpr>(expression)) {
        expression = parentheses->getSubExpr();
      } else if (const auto *cast = llvm::dyn_cast<clang::ImplicitCastExpr>(expression)) {
        const auto kind = cast->getCastKind();
        if (kind == clang::CK_NoOp || kind == clang::CK_LValueToRValue) {
          if (!admittedType(cast->getType()) ||
              !admittedType(cast->getSubExpr()->getType())) {
            reject(expression->getExprLoc(), "implicit conversion outside canonical types");
            return nullptr;
          }
          expression = cast->getSubExpr();
        } else if (kind == clang::CK_IntegralCast && isShape(cast->getType())) {
          // Clang's conversion of a nonnegative integer literal to Shape is
          // exact. No runtime scalar arithmetic or user evaluation is added.
          const auto *literal = llvm::dyn_cast<clang::IntegerLiteral>(
              cast->getSubExpr()->IgnoreParens());
          if (!literal || literal->getValue().getActiveBits() > 63) {
            reject(expression->getExprLoc(), "only exact nonnegative literal-to-Shape conversion is admitted");
            return nullptr;
          }
          expression = literal;
        } else {
          reject(expression->getExprLoc(), "implicit conversion is not admitted");
          return nullptr;
        }
      } else if (const auto *construction =
                     llvm::dyn_cast<clang::CXXConstructExpr>(expression)) {
        const clang::CXXConstructorDecl *constructor = construction->getConstructor();
        if ((!valueType(expression->getType()) &&
             !storageType(expression->getType())) ||
            !constructor->isImplicit() || !constructor->isTrivial() ||
            !constructor->isCopyOrMoveConstructor() ||
            construction->getNumArgs() != 1 ||
            !inHeader(constructor->getParent()->getLocation())) {
          reject(expression->getExprLoc(), "noncanonical construction or hidden special member");
          return nullptr;
        }
        expression = construction->getArg(0);
      } else {
        return expression;
      }
    }
    return nullptr;
  }
  bool bound(const clang::Expr *expression, const Environment &environment,
             Binding &binding, bool shape_literal = false) {
    expression = unwrap(expression);
    if (!expression) return false;
    if (const auto *reference = llvm::dyn_cast<clang::DeclRefExpr>(expression)) {
      const auto found = environment.find(reference->getDecl());
      if (found != environment.end()) {
        binding = found->second;
        return true;
      }
    }
    if (shape_literal) {
      if (const auto *literal = llvm::dyn_cast<clang::IntegerLiteral>(expression)) {
        if (literal->getValue().getActiveBits() <= 63) {
          binding.kind = BindingKind::Shape;
          binding.dimension.literal = literal->getValue().getZExtValue();
          return true;
        }
      }
    }
    return reject(expression->getExprLoc(),
                  "operation arguments must be immutable bound values/resources "
                  "or exact shape literals; nested calls and host expressions are forbidden");
  }
  bool argument(const clang::CallExpr *call, unsigned index, BindingKind kind,
                const Environment &environment, Binding &binding) {
    if (index >= call->getNumArgs() ||
        !bound(call->getArg(index), environment, binding, kind == BindingKind::Shape))
      return false;
    return binding.kind == kind ||
           reject(call->getArg(index)->getExprLoc(), "semantic argument kind mismatch");
  }
  bool numerical(const clang::Expr *expression, cr::NumericalProfile &profile) {
    expression = unwrap(expression);
    if (!expression) return false;
    const auto *reference = llvm::dyn_cast<clang::DeclRefExpr>(expression);
    const auto *constant = reference ?
        llvm::dyn_cast<clang::EnumConstantDecl>(reference->getDecl()) : nullptr;
    if (!constant || !inHeader(constant->getLocation()) ||
        constant->getDeclContext() != numerics_type_)
      return reject(expression->getExprLoc(), "numerics require a canonical explicit profile");
    if (constant->getName() == "strict_f32") profile = cr::NumericalProfile::StrictF32;
    else if (constant->getName() == "reassociate_f32") profile = cr::NumericalProfile::ReassociateF32;
    else if (constant->getName() == "host_libm_f32") profile = cr::NumericalProfile::HostLibmF32;
    else return reject(expression->getExprLoc(), "unsupported numerical profile");
    return true;
  }
  bool predicate(const clang::TemplateArgumentLoc &written, const clang::FunctionDecl *callee,
                 cr::Comparison &comparison) {
    // The folded template value alone would also accept casts, user-defined
    // conversions or arbitrary constant expressions. Bind the enumerator
    // itself and cross-check the selected specialization.
    const auto kind = written.getArgument().getKind();
    const clang::Expr *expr = kind == clang::TemplateArgument::Expression ? written.getSourceExpression() :
                              kind == clang::TemplateArgument::Integral ? written.getSourceIntegralExpression() : nullptr;
    while (expr) {
      if (!sourceNode(expr)) return false;
      if (const auto *c = llvm::dyn_cast<clang::ConstantExpr>(expr)) expr = c->getSubExpr();
      else if (const auto *p = llvm::dyn_cast<clang::ParenExpr>(expr)) expr = p->getSubExpr();
      else break;
    }
    const auto *ref = llvm::dyn_cast_or_null<clang::DeclRefExpr>(expr);
    const auto *constant = ref ? llvm::dyn_cast<clang::EnumConstantDecl>(ref->getDecl()) : nullptr;
    const auto *args = callee->getTemplateSpecializationArgs();
    if (!constant || !inHeader(constant->getLocation()) || constant->getDeclContext() != predicate_type_ ||
        !args || args->size() != 2 || (*args)[0].getKind() != clang::TemplateArgument::Integral ||
        !llvm::APSInt::isSameValue((*args)[0].getAsIntegral(), constant->getInitVal()))
      return reject(written.getLocation(), "select_cmp requires a canonical explicit Predicate enumerator");
    const auto name = constant->getName();
    if (name == "less") comparison = cr::Comparison::Less;
    else if (name == "less_equal") comparison = cr::Comparison::LessEqual;
    else if (name == "equal") comparison = cr::Comparison::Equal;
    else if (name == "not_equal") comparison = cr::Comparison::NotEqual;
    else if (name == "greater") comparison = cr::Comparison::Greater;
    else if (name == "greater_equal") comparison = cr::Comparison::GreaterEqual;
    else return reject(written.getLocation(), "unsupported select_cmp predicate");
    return true;
  }
  bool iterationBody(const clang::FunctionDecl *function, Scope scope, cr::Iteration &step) {
    const auto *body = llvm::dyn_cast<clang::CompoundStmt>(function->getBody());
    if (!body || !sourceNode(body))
      return reject(function->getLocation(), "iterate step requires an ordinary compound body");
    step.site = site(function->getSourceRange());
    Environment local;
    local[function->getParamDecl(0)] = {BindingKind::Value, 1, {}};
    local[function->getParamDecl(1)] = {BindingKind::Value, 2, {}};
    for (const auto *stmt : body->body()) {
      if (const auto *yield = llvm::dyn_cast<clang::ReturnStmt>(stmt)) {
        if (!sourceNode(yield) || stmt != body->body_back() || !yield->getRetValue())
          return reject(yield->getReturnLoc(), "iterate step requires a single terminal return");
        Binding next;
        if (!expression(yield->getRetValue(), local, step.body, scope, next))
          return false;
        if (next.kind != BindingKind::Value || next.id < 3)
          return reject(yield->getReturnLoc(), "iterate step must yield a local arithmetic result");
        if (scope == Scope::WholeStateStep) {
          if (step.body.size() != 1 || next.id != 3)
            return reject(yield->getReturnLoc(), "whole-state iterate must yield its single contraction");
          const auto &op = step.body.front();
          const auto rank = valueRank(function->getReturnType());
          const bool left = op.lhs == 2 && op.rhs == 1 && op.axis < 2 && op.axis2 == 0;
          const bool right = rank && op.lhs == 1 && op.rhs == 2 && op.axis == *rank - 1 && op.axis2 < 2;
          if (!rank || op.kind != cr::Operation::Kind::Contract || !(left || right))
            return reject(yield->getReturnLoc(),
                          "iterate must contract the matrix with the first state axis from the left "
                          "or the last state axis from the right");
        }
        // Source-specific diagnostics in addition to the neutral graph check.
        // All operands already dominate their uses in this closed local scope.
        std::set<cr::Id> used{next.id};
        for (const auto &op : step.body) {
          used.insert(op.lhs);
          used.insert(op.rhs);
        }
        for (const auto &op : step.body)
          if (!used.contains(op.result))
            return reject(yield->getReturnLoc(), "iterate step cannot contain dead operations");
        if (!used.contains(1))
          return reject(yield->getReturnLoc(), "iterate step must consume the carried state");
        step.yield_site = site(yield->getSourceRange());
        step.yield = next.id;
        return error_.empty();
      }
      // No general statements or ignored calls. Each declaration must issue
      // one local arithmetic operation; verifyProgram independently checks
      // reachability from yield, state use and the closed operand namespace.
      if (!llvm::isa<clang::DeclStmt>(stmt))
        return reject(stmt->getBeginLoc(), "iterate step admits only value definitions and return");
      const auto before = step.body.size();
      if (!statement(stmt, local, step.body, scope)) return false;
      if (step.body.size() != before + 1)
        return reject(stmt->getBeginLoc(), "iterate local requires one strict operation");
    }
    return reject(function->getLocation(), "iterate step requires a terminal return");
  }
  bool iteration(const clang::CallExpr *call, const clang::FunctionDecl *callee,
                 const Environment &environment, cr::Operation &operation) {
    const auto *count = unwrap(call->getArg(0));
    const auto *parameter = llvm::dyn_cast_or_null<clang::DeclRefExpr>(count);
    Binding trips, initial, invariant;
    if (!count || (!llvm::isa<clang::IntegerLiteral>(count) &&
                   !(parameter && llvm::isa<clang::ParmVarDecl>(parameter->getDecl()))) ||
        !argument(call, 0, BindingKind::Shape, environment, trips))
      return reject(call->getArg(0)->getExprLoc(),
                    "iterate count requires an exact nonnegative literal or by-value Shape parameter");
    if (!argument(call, 1, BindingKind::Value, environment, initial) ||
        !argument(call, 3, BindingKind::Value, environment, invariant)) return false;
    // Function-reference binding requires no decay or cast. Inspect the exact
    // expression; do not strip a user-supplied conversion or discarded effect.
    const auto *ref = llvm::dyn_cast<clang::DeclRefExpr>(call->getArg(2));
    const auto *function = ref ? llvm::dyn_cast<clang::FunctionDecl>(ref->getDecl()) : nullptr;
    if (!function || !sourceNode(ref) || ref->getFoundDecl() != function ||
        ref->hadMultipleCandidates() || ref->hasExplicitTemplateArgs() ||
        !inMain(function->getLocation()) || !function->doesThisDeclarationHaveABody())
      return reject(call->getArg(2)->getExprLoc(),
                    "iterate requires a direct unambiguous main-file step definition");
    // Bind the exact named definition to the trusted iterate overload.
    // A matrix seed and a matrix invariant can also denote a scalar lift.
    const auto stepType = callee->getParamDecl(2)->getType();
    if (!stepType->isLValueReferenceType() ||
        !context_.hasSameType(stepType->getPointeeType(), function->getType()))
      return reject(ref->getExprLoc(), "iterate step type differs from its canonical overload");
    const bool whole = valueType(function->getReturnType());
    const auto scope = whole ? Scope::WholeStateStep : Scope::ScalarStep;
    if (!validateFunction(function, scope)) return false;
    const auto seed = call->getArg(1)->getType();
    const auto resultType = callee->getReturnType();
    const auto fixed = call->getArg(3)->getType();
    if (whole) {
      if (!callee->getPrimaryTemplate() || !context_.hasSameType(seed, function->getReturnType()) ||
          !context_.hasSameType(seed, resultType) || !isRecord(fixed, value_type_))
        return reject(call->getExprLoc(), "whole-state iterate requires dense state and a fixed matrix");
    } else if (callee->getPrimaryTemplate()
                   ? (!valueType(seed) || valueRank(seed) != valueRank(resultType) ||
                      (!scalarType(fixed) && valueRank(seed) != valueRank(fixed)))
                   : (!scalarType(seed) || !scalarType(resultType) || !scalarType(fixed)))
      return reject(call->getExprLoc(),
                    "pointwise iterate requires a scalar or dense state and a scalar or matching dense invariant");
    operation.lhs = initial.id;
    operation.rhs = invariant.id;
    auto &step = operation.iteration.emplace();
    step.domain = whole ? cr::Iteration::Domain::WholeState : cr::Iteration::Domain::Pointwise;
    step.count = trips.dimension;
    if (!iterationBody(function, scope, step)) return false;
    if (steps_.definitions.insert(function).second) {
      const auto symbol = mangle(function);
      if (!steps_.symbols.insert(symbol).second)
        return reject(function->getLocation(), "iterate step symbol binding collision");
      using Kind = ClosedRegionHelperBinding::Kind;
      entry_binding_->iteration_steps.push_back(
          {qualifiedName(function), symbol, site(function->getBody()->getSourceRange()),
           whole ? Kind::WholeStateStep : Kind::ScalarStep});
    }
    steps_.operands.insert(ref);
    return error_.empty();
  }
  bool call(const clang::CallExpr *call, Environment &environment,
            std::vector<cr::Operation> &operations, Scope scope, Binding &result) {
    const bool helper = scope == Scope::Helper;
    const bool step = isStep(scope);
    if (!sourceNode(call) || llvm::isa<clang::CXXMemberCallExpr>(call) ||
        llvm::isa<clang::CXXOperatorCallExpr>(call))
      return reject(call->getExprLoc(), "member, virtual and operator calls are not admitted");
    const clang::FunctionDecl *callee = call->getDirectCallee();
    if (!callee) return reject(call->getExprLoc(), "indirect call is not admitted");
    // Verify the callee expression too: direct-callee recovery is not permission
    // to discard a comma expression or other hidden callee evaluation.
    const clang::Expr *callee_expression = call->getCallee();
    if (const auto *cast = llvm::dyn_cast<clang::ImplicitCastExpr>(callee_expression)) {
      if (cast->getCastKind() != clang::CK_FunctionToPointerDecay)
        return reject(call->getExprLoc(), "unadmitted callee conversion");
      callee_expression = cast->getSubExpr();
    }
    const auto *reference = llvm::dyn_cast<clang::DeclRefExpr>(callee_expression);
    if (!reference || !sourceNode(callee_expression) ||
        reference->getDecl()->getCanonicalDecl() != callee->getCanonicalDecl())
      return reject(call->getExprLoc(), "callee is not a direct authenticated declaration reference");
    const auto *primary = callee->getPrimaryTemplate();
    const auto *pattern = primary ? primary->getTemplatedDecl() : callee;
    const auto found = ops_.find(pattern->getCanonicalDecl());
    // Gate before helper expansion. Both scopes reuse the authenticated
    // overload and strict-profile checks, never the region's value allocator.
    if (scope == Scope::WholeStateStep &&
        (found == ops_.end() || !primary || found->second != "contract" || !operations.empty()))
      return reject(call->getExprLoc(), "whole-state iterate admits only one strict contract call");
    if (scope == Scope::ScalarStep &&
        (found == ops_.end() || primary ||
         (found->second != "mul" && found->second != "add" &&
          found->second != "sub" && found->second != "div") ||
         operations.size() >= cr::maxIterationBodyOps))
      return reject(call->getExprLoc(), "iterate step admits only bounded strict f32 add/sub/mul/div calls");
    if (found == ops_.end()) return helperCall(call, callee, environment, operations, result);
    const std::string &name = found->second;
    if (!authenticateOperation(callee, name)) return false;
    if ((step || name == "iterate") && (!reference->hasQualifier() || call->usesADL()))
      return reject(call->getExprLoc(), "iteration primitives require qualified direct calls");
    const bool reduceAxis = name == "sum_axis" || name == "max_axis";
    const unsigned axes = (name == "contract" || name == "swap_axes") ? 2 :
                          (reduceAxis || name == "broadcast") ? 1 : 0;
    const bool select = name == "select_cmp";
    if (reference->getNumTemplateArgs() != (select ? 1u : axes) ||
        (primary && (callee->getTemplateSpecializationKind() != clang::TSK_ImplicitInstantiation ||
                     !authenticateOwnedFunction(callee, true))))
      return reject(call->getExprLoc(), select ?
                    "select_cmp requires implicit instantiation with only the predicate explicit" :
                    "ranked primitives require implicit instantiation with explicit axes only");
    if (name == "complete")
      return reject(call->getExprLoc(), "completion is permitted only as the terminal region return");
    if (helper && (name == "read" || name == "publish" || name == "observe"))
      return reject(call->getExprLoc(), "pure helper cannot access external storage or effects");
    cr::Operation operation;
    operation.site = site(call->getSourceRange());
    operation.helper_calls = helper_sites_;
    if (axes) {
      const auto *args = callee->getTemplateSpecializationArgs();
      for (unsigned i = 0; i != axes; ++i) {
        if (!args || i >= args->size() || (*args)[i].getKind() != clang::TemplateArgument::Integral ||
            (*args)[i].getAsIntegral().uge(cr::maxDenseRank))
          return reject(call->getExprLoc(), "invalid compile-time axis");
        (i ? operation.axis2 : operation.axis) = (*args)[i].getAsIntegral().getZExtValue();
      }
    }
    Binding first, second;
    if (name == "iterate") {
      if (scope != Scope::Entry || !entry_binding_ || call->getNumArgs() != 4)
        return reject(call->getExprLoc(), "iterate requires a top-level experimental region site");
      operation.kind = cr::Operation::Kind::Iterate;
      if (!iteration(call, callee, environment, operation)) return false;
      operation.result = next_value_++;
      result = {BindingKind::Value, operation.result, {}};
    } else if (name == "read") {
      if (!call->getNumArgs()) return reject(call->getExprLoc(), "read requires a storage argument");
      const auto rank = storageRank(call->getArg(0)->getType());
      if (!rank || call->getNumArgs() != *rank + 1 ||
          (*rank == 0 ? !scalarType(callee->getReturnType()) : valueRank(callee->getReturnType()) != rank))
        return reject(call->getExprLoc(), "read requires a canonical storage rank and result type");
      if (!argument(call, 0, BindingKind::Storage, environment, first)) return false;
      for (unsigned i = 0; i < *rank; ++i) {
        Binding dim;
        if (!argument(call, i + 1, BindingKind::Shape, environment, dim)) return false;
        operation.read_extents.push_back(dim.dimension);
      }
      operation.kind = *rank == 0 ? cr::Operation::Kind::ReadScalar : cr::Operation::Kind::Read;
      operation.result = next_value_++;
      operation.resource = first.id;
      result = {BindingKind::Value, operation.result, {}};
    } else if (name == "gemm" || name == "gemv") {
      const bool vector = name == "gemv";
      if (call->getNumArgs() != (vector ? 4u : 3u) ||
          !argument(call, 0, BindingKind::Value, environment, first) ||
          !argument(call, 1, BindingKind::Value, environment, second) ||
          !numerical(call->getArg(vector ? 3 : 2), operation.numerical_profile)) return false;
      if (operation.numerical_profile == cr::NumericalProfile::HostLibmF32)
        return reject(call->getExprLoc(), "host_libm_f32 is exclusive to exp");
      if (vector) {
        auto *argument = unwrap(call->getArg(2));
        const auto *ref = llvm::dyn_cast_or_null<clang::DeclRefExpr>(argument);
        const auto *orientation = ref ? llvm::dyn_cast<clang::EnumConstantDecl>(ref->getDecl()) : nullptr;
        if (!orientation || !inHeader(orientation->getLocation()) ||
            orientation->getDeclContext() != orientation_type_ ||
            (orientation->getName() != "normal" && orientation->getName() != "transpose") ||
            operation.numerical_profile != cr::NumericalProfile::StrictF32)
          return reject(call->getExprLoc(), "GEMV requires a canonical matrix orientation and strict_f32");
        operation.orientation = orientation->getName() == "normal"
            ? cr::MatrixOrientation::Normal : cr::MatrixOrientation::Transpose;
      }
      operation.kind = vector ? cr::Operation::Kind::Gemv : cr::Operation::Kind::Gemm;
      operation.result = next_value_++;
      operation.lhs = first.id;
      operation.rhs = second.id;
      result = {BindingKind::Value, operation.result, {}};
    } else if (select) {
      if (helper || !primary || call->getNumArgs() != 5)
        return reject(call->getExprLoc(), "select_cmp requires a region and four tensor operands");
      if (!predicate(reference->getTemplateArgs()[0], callee, operation.comparison) ||
          !numerical(call->getArg(4), operation.numerical_profile)) return false;
      if (operation.numerical_profile != cr::NumericalProfile::StrictF32)
        return reject(call->getExprLoc(), "select_cmp requires strict_f32");
      const auto rank = valueRank(call->getType());
      unsigned i = 0;
      for (auto *edge : {&operation.lhs, &operation.rhs, &operation.on_true, &operation.on_false}) {
        if (!rank || valueRank(call->getArg(i)->getType()) != rank)
          return reject(call->getExprLoc(), "select_cmp requires equal-rank dense tensors");
        Binding operand;
        if (!argument(call, i++, BindingKind::Value, environment, operand)) return false;
        *edge = operand.id;
      }
      operation.kind = cr::Operation::Kind::SelectCmp;
      operation.result = next_value_++;
      result = {BindingKind::Value, operation.result, {}};
    } else if (name == "dot" || name == "mul" || name == "add" || name == "sum" ||
               name == "sub" || name == "div" || name == "sqrt" || name == "exp" || name == "max" ||
               name == "reshape_like" || axes) {
      const bool unary = name == "sum" || name == "max" || reduceAxis || name == "sqrt" ||
                         name == "exp" || name == "swap_axes";
      if (call->getNumArgs() != (unary ? 2u : 3u) ||
          !argument(call, 0, BindingKind::Value, environment, first) ||
          (!unary && !argument(call, 1, BindingKind::Value, environment, second)) ||
          !numerical(call->getArg(unary ? 1 : 2), operation.numerical_profile)) return false;
      if (name == "exp") {
        if (helper || operation.numerical_profile != cr::NumericalProfile::HostLibmF32)
          return reject(call->getExprLoc(), "exp requires a region and explicit host_libm_f32 permission");
      } else if (name == "swap_axes" || name == "reshape_like") {
        if (helper || operation.numerical_profile != cr::NumericalProfile::StrictF32)
          return reject(call->getExprLoc(), name + " requires a region and strict_f32");
      } else if (helper || operation.numerical_profile != cr::NumericalProfile::StrictF32)
        return reject(call->getExprLoc(), "scalar/tensor arithmetic requires a region and strict_f32");
      // Read the canonical resolved overload, not an unevaluated user's spelling.
      if (name == "sum") operation.kind = cr::Operation::Kind::Sum;
      else if (name == "max") operation.kind = cr::Operation::Kind::Max;
      else if (name == "dot") operation.kind = cr::Operation::Kind::Dot;
      else if (primary) {
        const auto rank = valueRank(call->getArg(0)->getType());
        if (!rank) return reject(call->getExprLoc(), "expected an immutable dense tensor operand");
        unsigned result_rank = *rank;
        if (reduceAxis) {
          operation.kind = name == "sum_axis" ? cr::Operation::Kind::ReduceAxis : cr::Operation::Kind::MaxAxis;
          --result_rank;
        } else if (name == "swap_axes") {
          operation.kind = cr::Operation::Kind::SwapAxes;
        } else if (name == "broadcast" || name == "contract" || name == "reshape_like") {
          const auto rhs = valueRank(call->getArg(1)->getType());
          if (!rhs) return reject(call->getExprLoc(), "expected a second immutable dense tensor operand");
          operation.kind = name == "broadcast" ? cr::Operation::Kind::Broadcast :
                           name == "reshape_like" ? cr::Operation::Kind::ReshapeLike : cr::Operation::Kind::Contract;
          result_rank = name == "contract" ? *rank + *rhs - 2 : *rhs;
        } else if (name == "sqrt" || name == "exp") {
          operation.kind = name == "sqrt" ? cr::Operation::Kind::Sqrt : cr::Operation::Kind::Exp;
        } else {
          operation.kind = cr::Operation::Kind::ElementwiseBinary;
          operation.elementwise = name == "mul" ? cr::ElementwiseKind::Mul :
              name == "sub" ? cr::ElementwiseKind::Sub : name == "div" ? cr::ElementwiseKind::Div :
              cr::ElementwiseKind::Add;
        }
        if (valueRank(callee->getReturnType()) != result_rank)
          return reject(call->getExprLoc(), "inconsistent canonical dense result type");
      } else {
        if (!scalarType(call->getArg(0)->getType()) ||
            (!unary && !scalarType(call->getArg(1)->getType())) ||
            !scalarType(callee->getReturnType()))
          return reject(call->getExprLoc(), "expected canonical f32 scalar operands and result");
        if (name == "mul") operation.kind = cr::Operation::Kind::ScalarMul;
        else if (name == "add") operation.kind = cr::Operation::Kind::ScalarAdd;
        else if (name == "sqrt") operation.kind = cr::Operation::Kind::Sqrt;
        else if (name == "exp") operation.kind = cr::Operation::Kind::Exp;
        else if (name == "sub" || name == "div") {
          operation.kind = cr::Operation::Kind::ElementwiseBinary;
          operation.elementwise = name == "sub" ? cr::ElementwiseKind::Sub : cr::ElementwiseKind::Div;
        } else return reject(call->getExprLoc(), "unsupported scalar operation");
      }
      operation.lhs = first.id;
      operation.rhs = second.id;
      operation.result = step ? operations.size() + 3 : next_value_++;
      result = {BindingKind::Value, operation.result, {}};
    } else if (name == "publish") {
      if (call->getNumArgs() != 2 ||
          !argument(call, 0, BindingKind::Value, environment, first) ||
          !argument(call, 1, BindingKind::Storage, environment, second)) return false;
      operation.kind = scalarType(call->getArg(0)->getType()) ? cr::Operation::Kind::PublishScalar : cr::Operation::Kind::Publish;
      operation.lhs = first.id;
      operation.resource = second.id;
    } else if (name == "observe") {
      if (call->getNumArgs() != 1 ||
          !argument(call, 0, BindingKind::Storage, environment, first)) return false;
      operation.kind = cr::Operation::Kind::Observe;
      operation.resource = first.id;
    } else {
      const bool axis = name == "extent";
      if (call->getNumArgs() != (axis ? 2u : 1u) ||
          !argument(call, 0, BindingKind::Value, environment, first)) return false;
      if (axis) {
        auto *literal = llvm::dyn_cast_or_null<clang::IntegerLiteral>(unwrap(call->getArg(1)));
        const auto rank = valueRank(call->getArg(0)->getType());
        if (!rank || !literal || literal->getValue().uge(*rank))
          return reject(call->getExprLoc(), "extent requires a literal axis within the tensor rank");
        result.dimension.axis = literal->getValue().getZExtValue();
      }
      result.kind = BindingKind::Shape;
      result.dimension.kind = axis ? cr::Dimension::Kind::ValueAxis : name == "rows" ? cr::Dimension::Kind::ValueRows
                                              : cr::Dimension::Kind::ValueColumns;
      result.dimension.reference = first.id;
      return true;
    }
    operations.push_back(std::move(operation));
    return true;
  }
  bool helperCall(const clang::CallExpr *call, const clang::FunctionDecl *callee,
                  Environment &environment, std::vector<cr::Operation> &operations,
                  Binding &result) {
    const clang::FunctionDecl *definition = callee->getDefinition();
    if (!definition || !validateFunction(definition, Scope::Helper))
      return reject(call->getExprLoc(), "unknown host call or unadmitted helper");
    if (policy_.experimental && entry_binding_) {
      bool source_value = isRecord(definition->getReturnType(), value_type_);
      for (const auto *parameter : definition->parameters())
        source_value = source_value || isRecord(parameter->getType(), value_type_);
      if (source_value) {
        const auto name = mangle(definition);
        if (std::none_of(entry_binding_->value_helpers.begin(),
                         entry_binding_->value_helpers.end(),
                         [&](const auto &item) { return item.mangled_name == name; }))
          entry_binding_->value_helpers.push_back(
              {qualifiedName(definition), name,
               site(definition->getBody()->getSourceRange(),
                    sources_.getFileID(definition->getBody()->getBeginLoc()))});
      }
    }
    if (active_helpers_.size() >= 16 ||
        active_helpers_.count(definition->getCanonicalDecl()))
      return reject(call->getExprLoc(), "recursive or excessive helper expansion");
    if (call->getNumArgs() != definition->getNumParams())
      return reject(call->getExprLoc(), "helper argument count mismatch");
    Environment helper_environment;
    for (unsigned index = 0; index < call->getNumArgs(); ++index) {
      Binding binding;
      const auto *parameter = definition->getParamDecl(index);
      if (!bound(call->getArg(index), environment, binding, isShape(parameter->getType())))
        return false;
      const bool compatible =
          (binding.kind == BindingKind::Value && isRecord(parameter->getType(), value_type_)) ||
          (binding.kind == BindingKind::Shape && isShape(parameter->getType()));
      if (!compatible)
        return reject(parameter->getLocation(), "pure helper parameters may only be Value or Shape");
      helper_environment[parameter] = binding;
    }
    active_helpers_.insert(definition->getCanonicalDecl());
    helper_sites_.push_back(site(call->getSourceRange()));
    const auto caller_file = active_file_;
    active_file_ = sources_.getFileID(definition->getBody()->getBeginLoc());
    const bool okay = body(definition, helper_environment, operations, true, result);
    active_file_ = caller_file;
    helper_sites_.pop_back();
    active_helpers_.erase(definition->getCanonicalDecl());
    return okay;
  }
  bool expression(const clang::Expr *expression, Environment &environment,
                  std::vector<cr::Operation> &operations, Scope scope, Binding &result) {
    expression = unwrap(expression);
    if (!expression) return false;
    if (const auto *invocation = llvm::dyn_cast<clang::CallExpr>(expression))
      return call(invocation, environment, operations, scope, result);
    return bound(expression, environment, result, true);
  }
  bool condition(const clang::Expr *expression, Environment &environment,
                 cr::Operation &operation) {
    if (!sourceNode(expression)) return false;
    expression = expression->IgnoreParens();
    const auto *comparison = llvm::dyn_cast<clang::BinaryOperator>(expression);
    if (!comparison || !comparison->isComparisonOp())
      return reject(expression->getExprLoc(), "shape-if requires one builtin shape comparison");
    Binding lhs, rhs;
    if (!bound(comparison->getLHS(), environment, lhs, true) ||
        !bound(comparison->getRHS(), environment, rhs, true) ||
        lhs.kind != BindingKind::Shape || rhs.kind != BindingKind::Shape)
      return reject(expression->getExprLoc(), "shape comparison operands must be Shape values");
    switch (comparison->getOpcode()) {
    case clang::BO_LT: operation.comparison = cr::Comparison::Less; break;
    case clang::BO_LE: operation.comparison = cr::Comparison::LessEqual; break;
    case clang::BO_EQ: operation.comparison = cr::Comparison::Equal; break;
    case clang::BO_NE: operation.comparison = cr::Comparison::NotEqual; break;
    case clang::BO_GT: operation.comparison = cr::Comparison::Greater; break;
    case clang::BO_GE: operation.comparison = cr::Comparison::GreaterEqual; break;
    default: return reject(expression->getExprLoc(), "unsupported shape comparison");
    }
    operation.condition_lhs = lhs.dimension;
    operation.condition_rhs = rhs.dimension;
    return true;
  }
  bool statement(const clang::Stmt *statement, Environment &environment,
                 std::vector<cr::Operation> &operations, Scope scope) {
    if (!sourceNode(statement)) return false;
    if (const auto *compound = llvm::dyn_cast<clang::CompoundStmt>(statement)) {
      Environment nested = environment;
      if (scope == Scope::Entry) scope = Scope::Nested;
      for (const clang::Stmt *child : compound->body())
        if (!this->statement(child, nested, operations, scope)) return false;
      return true;
    }
    if (const auto *declarations = llvm::dyn_cast<clang::DeclStmt>(statement)) {
      if (!declarations->isSingleDecl())
        return reject(statement->getBeginLoc(), "one immutable local binding per declaration required");
      const auto *variable = llvm::dyn_cast<clang::VarDecl>(declarations->getSingleDecl());
      if (!variable || !inBody(variable->getLocation()) || variable->hasAttrs() ||
          variable->hasGlobalStorage() || !variable->hasInit() ||
          !admittedType(variable->getType()))
        return reject(statement->getBeginLoc(),
                      "local binding has unsupported type, storage, attributes or initialization");
      if (!validateTypeLocation(variable->getTypeSourceInfo())) return false;
      Binding binding;
      if (!expression(variable->getInit(), environment, operations, scope, binding)) return false;
      const bool compatible =
          (binding.kind == BindingKind::Value && (valueType(variable->getType()) || scalarType(variable->getType()))) ||
          (binding.kind == BindingKind::Storage && storageType(variable->getType())) ||
          (binding.kind == BindingKind::Shape && isShape(variable->getType()));
      if (!compatible) return reject(variable->getLocation(), "local semantic type mismatch");
      environment[variable] = binding;
      return true;
    }
    if (const auto *branch = llvm::dyn_cast<clang::IfStmt>(statement)) {
      if (scope == Scope::Helper || branch->getInit() || branch->getConditionVariable() ||
          branch->isConstexpr() || branch->isConsteval() || !branch->getElse())
        return reject(branch->getIfLoc(),
                      "shape-if requires an explicit else, no init/constexpr, and a region body");
      cr::Operation operation;
      operation.kind = cr::Operation::Kind::ShapeIf;
      operation.site = site(branch->getSourceRange());
      operation.helper_calls = helper_sites_;
      if (!condition(branch->getCond(), environment, operation)) return false;
      Environment then_environment = environment, else_environment = environment;
      if (!this->statement(branch->getThen(), then_environment, operation.then_body, Scope::Nested) ||
          !this->statement(branch->getElse(), else_environment, operation.else_body, Scope::Nested))
        return false;
      operations.push_back(std::move(operation));
      return true;
    }
    if (const auto *invocation = llvm::dyn_cast<clang::CallExpr>(statement)) {
      Binding ignored;
      return call(invocation, environment, operations, scope, ignored);
    }
    return reject(statement->getBeginLoc(),
                  std::string("AST statement is outside the closed vocabulary: ") +
                      statement->getStmtClassName());
  }
  bool completionReturn(const clang::ReturnStmt *returned) {
    const clang::Expr *expression = returned->getRetValue();
    if (!expression || !sourceNode(expression) ||
        !isRecord(expression->getType(), result_type_))
      return reject(returned->getReturnLoc(), "terminal return requires canonical completion Result");
    if (const auto *cleanup = llvm::dyn_cast<clang::ExprWithCleanups>(expression)) {
      if (cleanup->getNumObjects() != 0)
        return reject(expression->getExprLoc(), "terminal completion has additional cleanup objects");
      expression = cleanup->getSubExpr();
    }
    if (const auto *temporary = llvm::dyn_cast<clang::CXXBindTemporaryExpr>(expression)) {
      const auto *destructor = temporary->getTemporary()->getDestructor();
      if (!sourceNode(temporary) || !isRecord(temporary->getType(), result_type_) ||
          !destructor || destructor->getParent()->getCanonicalDecl() != result_type_ ||
          !inHeader(destructor->getLocation()))
        return reject(expression->getExprLoc(), "terminal return has a noncanonical cleanup");
      expression = temporary->getSubExpr();
    }
    const auto *invocation = llvm::dyn_cast<clang::CallExpr>(expression);
    if (!invocation || !sourceNode(invocation) || invocation->getNumArgs() != 0 ||
        !isRecord(invocation->getType(), result_type_) ||
        llvm::isa<clang::CXXMemberCallExpr>(invocation) ||
        llvm::isa<clang::CXXOperatorCallExpr>(invocation))
      return reject(returned->getReturnLoc(), "only direct terminal completion is admitted");
    const auto *callee = invocation->getDirectCallee();
    const auto found = callee ? ops_.find(callee->getCanonicalDecl()) : ops_.end();
    if (found == ops_.end() || found->second != "complete" ||
        !authenticateOperation(callee, "complete"))
      return reject(returned->getReturnLoc(), "terminal completion declaration is not authoritative");
    const clang::Expr *target = invocation->getCallee();
    if (const auto *cast = llvm::dyn_cast<clang::ImplicitCastExpr>(target)) {
      if (cast->getCastKind() != clang::CK_FunctionToPointerDecay)
        return reject(target->getExprLoc(), "completion callee conversion is not admitted");
      target = cast->getSubExpr();
    }
    const auto *reference = llvm::dyn_cast<clang::DeclRefExpr>(target);
    if (!reference || !sourceNode(reference) ||
        reference->getDecl()->getCanonicalDecl() != callee->getCanonicalDecl())
      return reject(returned->getReturnLoc(), "completion callee has hidden host evaluation");
    entry_binding_->completion = site(returned->getSourceRange());
    return error_.empty();
  }
  bool body(const clang::FunctionDecl *function, Environment &environment,
            std::vector<cr::Operation> &operations, bool helper, Binding &result) {
    const auto *compound = llvm::dyn_cast<clang::CompoundStmt>(function->getBody());
    if (!compound || !sourceNode(compound))
      return reject(function->getLocation(), "function requires an ordinary compound body");
    const auto statements = compound->body();
    for (auto iterator = statements.begin(); iterator != statements.end(); ++iterator) {
      if (const auto *returned = llvm::dyn_cast<clang::ReturnStmt>(*iterator)) {
        if (!sourceNode(returned)) return false;
        if (std::next(iterator) != statements.end())
          return reject(returned->getReturnLoc(), "only a terminal helper return is admitted");
        if (!helper && policy_.experimental) return completionReturn(returned);
        if (!helper)
          return !returned->getRetValue() ||
                 reject(returned->getReturnLoc(), "region must not return a host value");
        if (!returned->getRetValue() ||
            !expression(returned->getRetValue(), environment, operations, Scope::Helper, result))
          return false;
        if ((result.kind == BindingKind::Value && isRecord(function->getReturnType(), value_type_)) ||
            (result.kind == BindingKind::Shape && isShape(function->getReturnType())))
          return true;
        return reject(returned->getReturnLoc(), "helper return semantic type mismatch");
      }
      if (!statement(*iterator, environment, operations, helper ? Scope::Helper : Scope::Entry)) return false;
    }
    return (!helper && !policy_.experimental) ||
           reject(function->getLocation(), "function requires one terminal semantic return");
  }

  clang::ASTContext &context_;
  const clang::Decl *anchor_;
  const detail::ClosedRegionASTPolicy &policy_;
  clang::SourceManager &sources_;
  const std::string &selected_;
  cr::Program &program_;
  std::string &error_;
  ClosedRegionEntryBinding *entry_binding_;
  bool has_storage_status_ = false;
  const clang::CXXRecordDecl *value_type_ = nullptr;
  const clang::CXXRecordDecl *storage_type_ = nullptr;
  const clang::CXXRecordDecl *result_type_ = nullptr;
  const clang::EnumDecl *numerics_type_ = nullptr, *orientation_type_ = nullptr, *predicate_type_ = nullptr;
  const clang::ClassTemplateDecl *view_template_ = nullptr, *value_template_ = nullptr;
  std::map<const clang::FunctionDecl *, std::string> ops_;
  std::set<const clang::FunctionDecl *> entries_;
  std::set<const clang::FunctionDecl *> selected_declarations_;
  std::set<const clang::FunctionDecl *> active_helpers_;
  StepUses steps_;
  std::vector<cr::SourceSite> helper_sites_;
  clang::FileID active_file_;
  std::map<unsigned, cr::Id> source_files_;
  cr::Id next_resource_ = 1, next_shape_ = 1, next_value_ = 1;
  std::size_t visited_nodes_ = 0;
};
} // namespace

struct AuthenticatedClosedRegionEvidence::Payload {
  cr::Program program;
  std::string source;
  std::string region_name;
  std::shared_ptr<const closed_region_host::HostInputSnapshot> host;
  std::optional<ClosedRegionEntryBinding> entry;
  std::optional<ExperimentalRegionHeaders> headers;
};
AuthenticatedClosedRegionEvidence::AuthenticatedClosedRegionEvidence(
    std::shared_ptr<const Payload> payload) : payload_(std::move(payload)) {}
const cr::Program &AuthenticatedClosedRegionEvidence::program() const {
  if (!payload_) throw std::logic_error("closed-region evidence is moved-from");
  return payload_->program;
}
const std::string &AuthenticatedClosedRegionEvidence::sourceSnapshot() const {
  if (!payload_) throw std::logic_error("closed-region evidence is moved-from");
  return payload_->source;
}
const std::string &AuthenticatedClosedRegionEvidence::regionName() const {
  if (!payload_) throw std::logic_error("closed-region evidence is moved-from");
  return payload_->region_name;
}
bool AuthenticatedClosedRegionEvidence::hasHostContext() const {
  return payload_ && static_cast<bool>(payload_->host);
}
const std::string &AuthenticatedClosedRegionEvidence::hostContextIdentity() const {
  static const std::string empty;
  return payload_ && payload_->host ? payload_->host->identity() : empty;
}
const std::optional<ClosedRegionEntryBinding> &
AuthenticatedClosedRegionEvidence::entryBinding() const {
  static const std::optional<ClosedRegionEntryBinding> empty;
  return payload_ ? payload_->entry : empty;
}

namespace detail {
std::shared_ptr<const closed_region_host::HostInputSnapshot>
ClosedRegionCompilationAccess::host(const AuthenticatedClosedRegionEvidence &evidence) {
  return evidence.payload_ ? evidence.payload_->host : nullptr;
}
const char *closedRegionOwnedHeaderPath() { return header_path; }
const char *closedRegionOwnedHeaderSource() { return closed_region_fixture_source; }
std::string closedRegionDigest(const std::string &bytes) { return digest(bytes); }
const char *experimentalRegionHeaderSource() { return experimental_region_source; }
const char *experimentalRegionStorageHeaderSource() { return experimental_region_storage_source; }
bool authenticateExperimentalRegionHeaders(
    clang::ASTContext &context, clang::FileManager &files,
    const ExperimentalRegionHeaders &headers, ClosedRegionASTPolicy &policy,
    std::string &error) {
  const auto authenticate = [&](const std::string &path, const char *expected,
                                 clang::FileID &result) {
    if (!llvm::sys::path::is_absolute(path) || path.size() > 4096 ||
        path.find('\0') != std::string::npos) {
      error = "experimental region requires bounded compiler-owned header paths";
      return false;
    }
    auto file = files.getFileRef(path);
    if (!file) {
      llvm::consumeError(file.takeError());
      error = "experimental canonical header is unavailable: " + path;
      return false;
    }
    result = context.getSourceManager().translateFile(&file->getFileEntry());
    bool invalid = false;
    if (result.isInvalid() ||
        context.getSourceManager().getBufferData(result, &invalid) != expected || invalid) {
      error = "experimental canonical header physical FileID or exact bytes disagree: " + path;
      return false;
    }
    return true;
  };
  policy.experimental = true;
  return authenticate(headers.region_path, experimental_region_source, policy.owned_header) &&
         authenticate(headers.storage_path, experimental_region_storage_source, policy.owned_storage_header);
}
bool authenticateProgramDeclarations(
    clang::ASTContext &context, const clang::Decl *anchor, clang::FileManager &files,
    const ExperimentalRegionHeaders &headers, ClosedRegionASTPolicy &policy,
    const std::string &input, std::string &error) {
  // Query the very same FileManager on capture and replay. Header-free TUs
  // need no owned declarations. An issued entry still requires both actual
  // definitions, even in a TU that supplied a shadow header instead.
  auto file = files.getFileRef(headers.region_path);
  if (!file) {
    llvm::consumeError(file.takeError());
    error = "experimental canonical header is unavailable: " + headers.region_path;
    return false;
  }
  if (context.getSourceManager().translateFile(&file->getFileEntry()).isInvalid())
    return true;
  if (!authenticateExperimentalRegionHeaders(context, files, headers, policy, error))
    return false;

  // This entry point produces no Program, binding or executable evidence.
  // Only the source identity is used for the shared diagnostic path.
  cr::Program diagnostic;
  diagnostic.source_identity = input;
  const std::string no_selection;
  Admission admission(context, anchor, no_selection, diagnostic, policy, error, nullptr);
  return admission.authenticateDeclarations();
}
bool sameClosedRegionEntryBinding(const ClosedRegionEntryBinding &a,
                                 const ClosedRegionEntryBinding &b) {
  const auto same_site = [](const cr::SourceSite &x, const cr::SourceSite &y) {
    return x.file_id == y.file_id && x.offset == y.offset && x.length == y.length &&
           x.line == y.line && x.column == y.column;
  };
  if (a.qualified_name != b.qualified_name || a.mangled_name != b.mangled_name ||
      a.signature_sha256 != b.signature_sha256 || !same_site(a.body, b.body) ||
      !same_site(a.completion, b.completion) || a.namespaces != b.namespaces ||
      a.parameters != b.parameters)
    return false;
  const auto same_helpers = [&](const auto &left, const auto &right) {
    return std::equal(left.begin(), left.end(), right.begin(), right.end(),
        [&](const auto &x, const auto &y) {
          return x.kind == y.kind && x.qualified_name == y.qualified_name && x.mangled_name == y.mangled_name &&
                 same_site(x.body, y.body);
        });
  };
  return same_helpers(a.value_helpers, b.value_helpers) &&
         same_helpers(a.iteration_steps, b.iteration_steps);
}
clang::FileID authenticateClosedRegionHeader(clang::ASTContext &context,
                                             clang::FileManager &files,
                                             std::string &error) {
  auto entry = files.getFileRef(header_path);
  if (!entry) {
    llvm::consumeError(entry.takeError());
    error = "compiler-owned declaration file was not resolved";
    return {};
  }
  const auto id = context.getSourceManager().translateFile(&entry->getFileEntry());
  bool invalid = false;
  if (id.isInvalid() || context.getSourceManager().getBufferData(id, &invalid) !=
                            closed_region_fixture_source || invalid) {
    error = "compiler-owned declaration FileID or exact immutable bytes disagree";
    return {};
  }
  return id;
}
bool admitClosedRegionParsedAST(clang::ASTContext &context,
                               const clang::Decl *anchor,
                               const std::string &selected, cr::Program &program,
                               const ClosedRegionASTPolicy &policy,
                               std::string &error, ClosedRegionEntryBinding *entry) {
  Admission admission(context, anchor, selected, program, policy, error, entry);
  return admission.run() && cr::verifyProgram(program, error);
}
ClosedRegionAdmissionResult ClosedRegionEvidenceIssuer::host(
    cr::Program program,
    std::shared_ptr<const closed_region_host::HostInputSnapshot> snapshot,
    const std::string &region_name, std::optional<ClosedRegionEntryBinding> entry,
    std::optional<ExperimentalRegionHeaders> headers) {
  ClosedRegionAdmissionResult result;
  result.syntax_valid = true;
  auto payload = std::make_shared<AuthenticatedClosedRegionEvidence::Payload>();
  payload->program = std::move(program);
  payload->source = snapshot->sourceSnapshot();
  payload->region_name = region_name;
  payload->host = std::move(snapshot);
  payload->entry = std::move(entry);
  payload->headers = std::move(headers);
  result.evidence = AuthenticatedClosedRegionEvidence(std::move(payload));
  return result;
}
} // namespace detail

ClosedRegionAdmissionResult admitClosedRegionSource(
    const std::string &source, const std::string &source_identity,
    const std::string &region_name) {
  ClosedRegionAdmissionResult result;
  if (source.empty() || source.size() > 1024 * 1024 || source_identity.empty() ||
      source_identity.size() > 4096 || region_name.empty() ||
      source.find('\0') != std::string::npos || hasPreprocessing(source)) {
    result.error = "closed-region fixture requires a bounded immutable source, identity, "
                   "and no preprocessing directives or embedded NUL";
    return result;
  }
  auto filesystem = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  filesystem->setCurrentWorkingDirectory("/");
  detail::ClosedClangDiagnostics diagnostics;
  const std::vector<std::string> arguments = {
      "-x", "c++", "-std=c++20", "-fsyntax-only", "-nostdinc", "-nostdinc++",
      "-fno-modules", "-fno-delayed-template-parsing", "-include", header_path};
  const clang::tooling::FileContentMappings files = {
      {header_path, detail::closed_region_fixture_source}};
  auto ast = clang::tooling::buildASTFromCodeWithArgs(
      source, arguments, input_path, "clang-tool",
      std::make_shared<clang::PCHContainerOperations>(),
      clang::tooling::getClangStripDependencyFileAdjuster(), files,
      &diagnostics, filesystem);
  if (!ast || diagnostics.failed() || ast->getDiagnostics().hasErrorOccurred()) {
    result.error = "closed-region Clang syntax/type validation failed: " + diagnostics.text();
    return result;
  }
  result.syntax_valid = true;
  cr::Program program;
  program.source_identity = source_identity;
  program.source_sha256 = digest(source);
  program.header_sha256 = digest(detail::closed_region_fixture_source);
  program.compiler_identity = clang::getClangFullVersion();
  if (ast->isMainFileAST() || ast->top_level_empty()) {
    result.error = "inspection requires a fresh source AST";
    return result;
  }
  detail::ClosedRegionASTPolicy policy;
  policy.owned_header = detail::authenticateClosedRegionHeader(
      ast->getASTContext(), ast->getFileManager(), result.error);
  if (!detail::admitClosedRegionParsedAST(ast->getASTContext(),
      *ast->top_level_begin(), region_name, program, policy, result.error)) return result;
  auto payload = std::make_shared<AuthenticatedClosedRegionEvidence::Payload>();
  payload->program = std::move(program);
  payload->source = source;
  payload->region_name = region_name;
  result.evidence = AuthenticatedClosedRegionEvidence(std::move(payload));
  return result;
}

bool verifyClosedRegionMatchesEvidence(
    const AuthenticatedClosedRegionEvidence &evidence, mlir::ModuleOp module,
    std::string &error) {
  if (!evidence.payload_) {
    error = "closed-region source pairing requires nonempty admission evidence";
    return false;
  }
  if (evidence.payload_->host) {
    cr::Program replay;
    ClosedRegionEntryBinding entry;
    // An issued seal authenticates historical immutable inputs. Live files
    // are checked before issuance, never substituted into later replay.
    if (!detail::replayClosedRegionHost(*evidence.payload_->host,
          evidence.regionName(), replay, error,
          evidence.payload_->headers ? &*evidence.payload_->headers : nullptr,
          evidence.payload_->entry ? &entry : nullptr)) return false;
    if (evidence.payload_->entry &&
        !detail::sameClosedRegionEntryBinding(*evidence.payload_->entry, entry)) {
      error = "experimental function/signature/body/helper source binding disagrees with replay";
      return false;
    }
    return cr::verifyModuleMatchesProgram(replay, module, error);
  }
  const auto replay = admitClosedRegionSource(
      evidence.sourceSnapshot(), evidence.program().source_identity, evidence.regionName());
  if (!replay) {
    error = "sealed source failed re-admission: " + replay.error;
    return false;
  }
  return cr::verifyModuleMatchesProgram(replay.evidence->program(), module, error);
}
} // namespace matcore::mdslc::frontend
