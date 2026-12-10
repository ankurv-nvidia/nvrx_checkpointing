
#include "binding.h"
#include "checkpoint.h"
#include "distcp.h"
#include "messages.h"
#include "state.h"
#include "tensor.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <future>
#include <mutex>

namespace nb   = nanobind;
namespace cipc = checkpoint::ipc;

static constexpr std::string_view StateTypeName(StateNode::Type const& type)
{
    switch (type)
    {
    case StateNode::Type::Invalid: return "Invalid";
    case StateNode::Type::Dict: return "Dict";
    case StateNode::Type::Scalar: return "Scalar";
    case StateNode::Type::DynamicSizeBlob: return "DynamicSizeBlob";
    case StateNode::Type::DTensor: return "DTensor";
    case StateNode::Type::FixedSizeBlob: return "FixedSizeBlob";
    case StateNode::Type::Unknown: break;
    }
    return "Unknown";
}

static bool
RefreshTensorShard(DTensor& registered, TensorShard const& supplied, std::string_view path, std::string_view synchronizationState)
{
    auto previousShard = std::ranges::find_if(
        registered.shards, [&](TensorShard const& shard) { return shard.rank == supplied.rank && shard.sharddim == supplied.sharddim; });
    if (previousShard == registered.shards.end()) { return false; }
    if (previousShard->storageSize != supplied.storageSize)
    {
        throw std::runtime_error(fmt::format("State '{}' changed serialized size after registry synchronization: {} != {} bytes {}",
                                             path,
                                             supplied.storageSize,
                                             previousShard->storageSize,
                                             synchronizationState));
    }
    auto expectedShard   = *previousShard;
    expectedShard.handle = supplied.handle;
    expectedShard.device = supplied.device;
    registered.shards.erase(previousShard);
    registered.shards.insert(expectedShard);
    return true;
}
static DTensor& ShardedState(StateNode::Variant& data)
{
    if (std::holds_alternative<StateNode::FixedSizeBlob>(data)) { return std::get<StateNode::FixedSizeBlob>(data); }
    return std::get<DTensor>(data);
}

static DTensor const& ShardedState(StateNode::Variant const& data)
{
    if (std::holds_alternative<StateNode::FixedSizeBlob>(data)) { return std::get<StateNode::FixedSizeBlob>(data); }
    return std::get<DTensor>(data);
}

static bool IsShardedState(StateNode::Variant const& data)
{ return std::holds_alternative<DTensor>(data) || std::holds_alternative<StateNode::FixedSizeBlob>(data); }

namespace
{
struct PythonStateTree
{
    struct Accessor : PyStateDictAccessor
    {
        Accessor(StateTree* registry, PythonStateTree* state) : _registry(registry), _state(state) {}

        [[nodiscard]] RankTopology GetRankTopo() const override { return _registry->Topo(); }
        [[nodiscard]] std::string  GetNodeId(StateNode::Handle node) const override;

        StateNode* AddDictionaryChild(StateNode::Handle parent, std::string_view name) override;
        StateNode* RegisterState(StateNode::Handle parent, std::string_view name, StateNode::Variant data) override;
        StateNode* RegisterStateByFQN(std::string_view fqn, StateNode::Variant data) override;
        void       AcquireTensorObjectRefForSnapshot(StateNode::Handle node, nb::object const& obj) override;
        void       RetainQuantHeader(std::unique_ptr<checkpoint::quant::Header> header) override;
        uint64_t   RetainBlobData(std::vector<char> data) override;

        private:
        StateTree*       _registry{nullptr};
        PythonStateTree* _state{nullptr};
    };

    explicit PythonStateTree(cipc::SessionId sessionId, RankTopology topology) : _localRegistry(sessionId, std::move(topology)) {}

    ~PythonStateTree()
    {
        if (Py_IsInitialized() != 0)
        {
            {
                nb::gil_scoped_release release;
                try
                {
                    WaitForAsyncCalls();
                } catch (std::exception const& ex)
                {
                    fmt::print(stderr, "Unhandled asynchronous state registration error: {}\n", ex.what());
                }
            }
            OnSnapshotComplete_();
        }
        else
        {
            for (auto& object : _tensorRefObjects) { static_cast<void>(object.release()); }
            static_cast<void>(_dictToScan.release());
        }
    }

    CLASS_DELETE_COPY_AND_MOVE(PythonStateTree);

    void FinalizeRegistry()
    {
        ChainAsyncCall([this] {
            if (!_snapshotRegistry)
            {
                FinalizeStateRegistry(_localRegistry);
                _snapshotRegistry = GetSnapshotRegistry(_localRegistry);
                Scan(*_snapshotRegistry);
            }
        });
    }

    void RegisterStateDict(nb::dict stateDict)
    {
        ChainAsyncCall([this, stateDict = std::move(stateDict)] mutable {
            {
                nb::gil_scoped_acquire acquire;
                _dictToScan = stateDict;
            }
            Scan(SnapshotRegistry());
        });
    }

    void Scan(StateTree& registry);
    void SaveCheckpoint(cipc::SnapshotId iteration, std::filesystem::path const& dirpath);

    template <typename TCall> void ChainAsyncCall(TCall&& call)    // NOLINT(cppcoreguidelines-missing-std-forward)
    {
        std::scoped_lock lock(_asyncMutex);
        _async = std::async(std::launch::async,
                            [previous = std::move(_async), next = std::function<void()>(std::forward<TCall>(call))] mutable {
                                try
                                {
                                    if (previous.valid()) { previous.get(); }
                                    next();
                                } catch (...)
                                {
                                    nb::gil_scoped_acquire acquire;
                                    next = {};
                                    throw;
                                }
                                {
                                    nb::gil_scoped_acquire acquire;
                                    next = {};
                                }
                            });
    }

    void WaitForAsyncCalls()
    {
        std::scoped_lock lock(_asyncMutex);
        if (_async.valid()) { _async.get(); }
    }

    [[nodiscard]] StateTree&       SnapshotRegistry() { return _snapshotRegistry ? *_snapshotRegistry : _localRegistry; }
    [[nodiscard]] StateTree const& SnapshotRegistry() const { return _snapshotRegistry ? *_snapshotRegistry : _localRegistry; }

    void SetStartedAt(int64_t startedAt) { SnapshotRegistry().startedAt = std::chrono::nanoseconds{startedAt}; }

    private:
    void ReleasePythonObjects_();

    void OnSnapshotComplete_()
    {
        {
            nb::gil_scoped_acquire acquire;
            ReleasePythonObjects_();
        }
    }

    RankTopology const                                      _topology;
    StateTree                                               _localRegistry;
    std::shared_ptr<StateTree>                              _snapshotRegistry;
    nb::dict                                                _dictToScan;
    std::vector<nb::object>                                 _tensorRefObjects;
    std::vector<std::unique_ptr<checkpoint::quant::Header>> _quantHeaders;
    std::vector<std::vector<char>>                          _blobStorage;
    std::mutex                                              _asyncMutex;
    std::future<void>                                       _async;
};
}    // namespace

StateNode* PythonStateTree::Accessor::AddDictionaryChild(StateNode::Handle parent, std::string_view name)
{
    // TODO_NO_REPARENT : We need to traverse the dictionary even if the node isnt in the snapshotTree
    if (parent == StateNode::Handle::Invalid) { return nullptr; }
    if (_registry->IsFinalized())
    {
        auto const parentPath = _registry->GetNodeId(parent);
        auto const fqn        = parentPath.empty() ? std::string(name) : fmt::format("{}.{}", parentPath, name);
        auto const handle     = _registry->FindNodeByFQN(fqn);
        // TODO_NO_REPARENT : We need to traverse the dictionary even if the node isnt in the snapshotTree
        if (handle == StateNode::Handle::Invalid) { return nullptr; }
        auto& child = _registry->GetNode(handle);
        if (!std::holds_alternative<StateNode::Dict>(child.data))
        {
            throw std::runtime_error(fmt::format("supplied state '{}' changed container type", _registry->GetNodeId(child.handle)));
        }
        return &child;
    }
    auto& child = _registry->AddChild(parent, name);
    child.data  = StateNode::Dict{};
    return &child;
}

StateNode* PythonStateTree::Accessor::RegisterStateByFQN(std::string_view fqn, StateNode::Variant data)
{
    if (_registry->IsFinalized())
    {
        auto const handle = _registry->FindNodeByFQN(fqn);
        if (handle == StateNode::Handle::Invalid) { return nullptr; }
        auto const& node = _registry->GetNode(handle);
        return RegisterState(node.parent, node.name, std::move(data));
    }
    auto [name, parent] = _registry->FindOrAddNodeByFQN(fqn);
    return RegisterState(parent, name, std::move(data));
}

StateNode* PythonStateTree::Accessor::RegisterState(StateNode::Handle parent, std::string_view stateName, StateNode::Variant data)
{
    if (parent == StateNode::Handle::Invalid) { return nullptr; }
    if (!_registry->IsFinalized())
    {
        auto [exists, childHandle] = _registry->FindChildNodeIfExists(parent, stateName);
        if (exists)
        {
            auto& child = _registry->GetNode(childHandle);
            if (IsShardedState(child.data) && data.index() == child.data.index())
            {
                auto&       registered = ShardedState(child.data);
                auto const& supplied   = ShardedState(data);
                auto const  path       = _registry->GetNodeId(child.handle);
                if (registered.durableDtype != supplied.durableDtype || registered.fulldim != supplied.fulldim)
                {
                    throw std::runtime_error(fmt::format("State '{}' changed tensor metadata before registry synchronization", path));
                }
                bool const fixedBlob = std::holds_alternative<StateNode::FixedSizeBlob>(data);
                for (auto const& shard : supplied.shards)
                {
                    if (!RefreshTensorShard(registered, shard, path, "before registry synchronization")) { registered.AddShard(shard); }
                }
                return &child;
            }
            throw std::runtime_error(fmt::format("State '{}' was registered more than once before registry synchronization "
                                                 "(existing type {}, supplied type {})",
                                                 _registry->GetNodeId(child.handle),
                                                 StateTypeName(static_cast<StateNode::Type>(child.data.index())),
                                                 StateTypeName(static_cast<StateNode::Type>(data.index()))));
        }
        auto& child = _registry->AddChild(parent, stateName);
        child.data  = std::move(data);
        return &child;
    }

    auto const parentPath  = _registry->GetNodeId(parent);
    auto const fqn         = parentPath.empty() ? std::string(stateName) : fmt::format("{}.{}", parentPath, stateName);
    auto const childHandle = _registry->FindNodeByFQN(fqn);
    if (childHandle == StateNode::Handle::Invalid) { return nullptr; }

    auto& child = _registry->GetNode(childHandle);
    if (child.data.index() != data.index())
    {
        throw std::runtime_error(fmt::format("supplied state '{}' changed registered type", _registry->GetNodeId(child.handle)));
    }
    auto const path = _registry->GetNodeId(child.handle);
    if (data.index() == static_cast<size_t>(StateNode::Type::Scalar))
    {
        auto&       previous = std::get<StateNode::Scalar>(child.data);
        auto const& current  = std::get<StateNode::Scalar>(data);
        if (current.GetType() != previous.GetType())
        {
            throw std::runtime_error(fmt::format("State '{}' changed scalar type after registry synchronization", path));
        }
        static_cast<Primitives64Bit&>(previous) = static_cast<Primitives64Bit const&>(current);
    }
    else if (data.index() == static_cast<size_t>(StateNode::Type::DynamicSizeBlob))
    {
        auto&       previous = std::get<StateNode::DynamicSizeBlob>(child.data);
        auto const& current  = std::get<StateNode::DynamicSizeBlob>(data);
        previous.handle      = current.handle;
        previous.storageSize = current.storageSize;
    }
    else if (IsShardedState(data))
    {
        auto&       previous = ShardedState(child.data);
        auto const& current  = ShardedState(data);
        if (current.durableDtype != previous.durableDtype || current.fulldim != previous.fulldim)
        {
            throw std::runtime_error(fmt::format("State '{}' changed tensor metadata after registry synchronization", path));
        }
        bool captured = false;
        for (auto const& currentShard : current.shards)
        {
            captured = RefreshTensorShard(previous, currentShard, path, "after registry synchronization") || captured;
        }
        if (!captured) { return nullptr; }
    }
    return &child;
}

void PythonStateTree::Accessor::AcquireTensorObjectRefForSnapshot(StateNode::Handle /* node */, nb::object const& obj)
{ _state->_tensorRefObjects.push_back(obj); }

void PythonStateTree::Accessor::RetainQuantHeader(std::unique_ptr<checkpoint::quant::Header> header)
{ _state->_quantHeaders.push_back(std::move(header)); }

uint64_t PythonStateTree::Accessor::RetainBlobData(std::vector<char> data)
{
    _state->_blobStorage.push_back(std::move(data));
    return reinterpret_cast<uint64_t>(_state->_blobStorage.back().data());
}

// TODO_NO_REPARENT : We need to traverse the dictionary even if the node isnt in the snapshotTree
std::string PythonStateTree::Accessor::GetNodeId(StateNode::Handle node) const
{ return node == StateNode::Handle::Invalid ? std::string{} : _registry->GetNodeId(node); }

void PythonStateTree::ReleasePythonObjects_()
{
    _tensorRefObjects.clear();
    _quantHeaders.clear();
    _blobStorage.clear();
    _dictToScan.reset();
}

void PythonStateTree::Scan(StateTree& registry)
{
    std::unordered_set<PyObject*> visited;

    Accessor accessor{&registry, this};
    RegisterStateDictRecr(accessor, StateNode::Handle::Root, _dictToScan, true, visited);
}

void PythonStateTree::SaveCheckpoint(cipc::SnapshotId iteration, std::filesystem::path const& dirpath)
{

    if (!_snapshotRegistry) { throw std::runtime_error("Snapshot registry is not available"); }
    ::SaveCheckpoint(*_snapshotRegistry, iteration, dirpath);
    OnSnapshotComplete_();
}

static StateNode::Scalar ScalarState(nb::handle obj)
{
    if (nb::isinstance<int64_t>(obj)) { return StateNode::Scalar{nb::cast<int64_t>(obj)}; }
    if (nb::isinstance<double>(obj)) { return StateNode::Scalar{nb::cast<double>(obj)}; }
    if (nb::isinstance<bool>(obj)) { return StateNode::Scalar{nb::cast<bool>(obj)}; }
    throw std::out_of_range("Conversion of nanobind::object to Scalar failed");
}

static std::vector<char> SliceBlob(nb::handle value)
{
    struct SliceData
    {
        int64_t start{};
        int64_t stop{};
        int64_t step{};
    } data{};
    auto obj                      = nb::cast<nb::slice>(value);
    auto [start, stop, step, len] = obj.compute(std::numeric_limits<long>::max());
    data.start                    = start;
    data.stop                     = stop;
    data.step                     = step;
    auto const* begin             = reinterpret_cast<char const*>(&data);    // NOLINT
    return {begin, begin + sizeof(data)};
}

static std::vector<char> StringBlob(nb::handle value)
{
    Py_ssize_t  size = 0;
    auto const* text = PyUnicode_AsUTF8AndSize(value.ptr(), &size);
    if (text == nullptr) { throw nb::python_error(); }
    return {text, text + size};    // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

static std::vector<char> BytesBlob(nb::handle value)
{
    auto const bytes = nb::cast<nb::bytes>(value);
    return {bytes.c_str(), bytes.c_str() + bytes.size()};
}

template <typename T, typename TPy> static std::vector<char> TrivialTupleBlob(nb::handle value)
{
    auto              obj = nb::cast<TPy>(value);
    std::vector<char> data(sizeof(T) * obj.size());
    auto*             ptr = reinterpret_cast<T*>(data.data());                   // NOLINT
    for (size_t i = 0; i < obj.size(); ++i) { ptr[i] = nb::cast<T>(obj[i]); }    // NOLINT
    return data;
}

template <typename TPy> static std::vector<char> StringTupleBlob(nb::handle value)
{
    std::vector<char> data;
    for (auto item : nb::cast<TPy>(value))
    {
        auto const     text = StringBlob(item);
        uint64_t const size = text.size();
        auto const*    head = reinterpret_cast<char const*>(&size);    // NOLINT
        data.insert(data.end(), head, head + sizeof(size));            // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        data.insert(data.end(), text.begin(), text.end());
    }
    return data;
}

static std::vector<char> EnumListBlob(nb::list const& obj)
{
    std::vector<int64_t> values(obj.size());
    for (size_t i = 0; i < obj.size(); ++i) { values[i] = nb::cast<int64_t>(obj[i].attr("value")); }
    auto const* data = reinterpret_cast<char const*>(values.data());    // NOLINT
    return {data, data + (sizeof(int64_t) * values.size())};
}

static std::vector<char> PythonRngStateBlob(nb::tuple const& tuple)
{
    auto              state = nb::cast<nb::tuple>(tuple[1]);
    std::vector<char> data((state.size() + 1) * sizeof(int64_t));
    auto*             ptr = reinterpret_cast<int64_t*>(data.data());    // NOLINT
    ptr[0]                = nb::cast<int64_t>(tuple[0]);                // NOLINT
    for (size_t i = 0; i < state.size(); i++)
    {
        ptr[i + 1] = nb::cast<int64_t>(state[i]);    // NOLINT
    }
    return data;
}

static std::vector<char> NumPyRngStateBlob(nb::tuple const& tuple)
{
    auto       name    = nb::cast<nb::str>(tuple[0]);
    auto       state   = nb::cast<nb::ndarray<uint32_t>>(tuple[1]);
    auto       state1  = nb::cast<int64_t>(tuple[2]);
    auto       state2  = nb::cast<int64_t>(tuple[3]);
    auto       state3  = nb::cast<double>(tuple[4]);
    Py_ssize_t len     = 0;
    auto*      nameptr = reinterpret_cast<char*>(PyUnicode_AsWideCharString(name.ptr(), &len));    // NOLINT
    if (nameptr == nullptr) { throw nb::python_error(); }
    auto rngNameLen = static_cast<uint16_t>(len);

    auto size
        = sizeof(rngNameLen) + (rngNameLen * sizeof(wchar_t)) + (state.size() * sizeof(uint32_t)) + (sizeof(int64_t) * 2) + sizeof(state3);
    std::vector<char> data(size);
    size_t            offset = 0;
    auto              append = [&](void const* source, size_t bytes) {
        std::memcpy(data.data() + offset, source, bytes);
        offset += bytes;
    };
    append(&rngNameLen, sizeof(rngNameLen));
    append(nameptr, rngNameLen * sizeof(wchar_t));
    append(state.data(), state.size() * sizeof(uint32_t));
    append(&state1, sizeof(state1));
    append(&state2, sizeof(state2));
    append(&state3, sizeof(state3));

    assert(offset == size);
    PyMem_Free(nameptr);
    return data;
}

static std::string_view BlobView(StateNode const& node)
{
    auto const& blob = std::get<StateNode::DynamicSizeBlob>(node.data);
    return {reinterpret_cast<char const*>(blob.handle), blob.storageSize};    // NOLINT
}

template <typename T> static std::vector<T> BlobValues(std::string_view data)
{
    if (data.size() % sizeof(T) != 0) { throw std::runtime_error("Checkpoint blob size is not a multiple of its element size"); }
    std::vector<T> values(data.size() / sizeof(T));
    std::memcpy(values.data(), data.data(), data.size());
    return values;
}

static nb::object ScalarValue(StateTree const& /* tree */, StateNode const& node, nb::handle current)
{
    auto const& scalar = std::get<StateNode::Scalar>(node.data);
    auto const  type   = scalar.GetType();
    auto const  typed  = [current](nb::handle value) { return current.is_none() ? nb::borrow(value) : current.type()(value); };
    if (Primitives64Bit::Type::IsFloat(type)) { return typed(nb::cast(scalar.Cast<double>())); }
    if (Primitives64Bit::Type::IsBoolean(type)) { return typed(nb::cast(scalar.Cast<bool>())); }
    if (Primitives64Bit::Type::IsUnsigned(type)) { return typed(nb::cast(scalar.Cast<uint64_t>())); }
    return typed(nb::cast(scalar.Cast<int64_t>()));
}

static nb::object StringValue(StateTree const& /* tree */, StateNode const& node, nb::handle /* current */)
{
    auto const text = BlobView(node);
    return nb::str(text.data(), text.size());
}

static nb::object BytesValue(StateTree const& /* tree */, StateNode const& node, nb::handle /* current */)
{
    auto const data = BlobView(node);
    return nb::bytes(data.data(), data.size());
}

static nb::object SliceValue(StateTree const& /* tree */, StateNode const& node, nb::handle /* current */)
{
    auto const bounds = BlobValues<int64_t>(BlobView(node));
    if (bounds.size() != 3) { throw std::runtime_error("Checkpoint slice holds three bounds"); }
    return nb::slice(bounds[0], bounds[1], bounds[2]);
}

template <typename T, typename TPy>
static nb::object TrivialTupleValue(StateTree const& /* tree */, StateNode const& node, nb::handle /* current */)
{
    nb::list items;
    for (auto const value : BlobValues<T>(BlobView(node))) { items.append(value); }
    return TPy(items);
}

template <typename TPy> static nb::object StringTupleValue(StateTree const& /* tree */, StateNode const& node, nb::handle /* current */)
{
    nb::list items;
    for (auto data = BlobView(node); !data.empty();)
    {
        uint64_t size{};
        if (data.size() < sizeof(size)) { throw std::runtime_error("Checkpoint string sequence is truncated"); }
        std::memcpy(&size, data.data(), sizeof(size));
        data.remove_prefix(sizeof(size));
        if (size > data.size()) { throw std::runtime_error("Checkpoint string sequence is truncated"); }
        auto const text = data.substr(0, size);
        items.append(nb::str(text.data(), text.size()));
        data.remove_prefix(size);
    }
    return TPy(items);
}

static nb::object EnumListValue(StateTree const& /* tree */, StateNode const& node, nb::handle current)
{
    auto const members = nb::cast<nb::list>(current);
    auto const values  = BlobValues<int64_t>(BlobView(node));
    nb::list   items;
    for (size_t i = 0; i < values.size(); ++i) { items.append(members[std::min(i, members.size() - 1)].type()(values[i])); }
    return items;
}

static nb::object PythonRngStateValue(StateTree const& /* tree */, StateNode const& node, nb::handle /* current */)
{
    auto const words = BlobValues<int64_t>(BlobView(node));
    if (words.empty()) { throw std::runtime_error("Checkpoint Python RNG state is empty"); }
    nb::list state;
    for (auto const word : std::span(words).subspan(1)) { state.append(word); }
    return nb::make_tuple(words[0], nb::tuple(state), nb::none());
}

static nb::object NumPyRngStateValue(StateTree const& /* tree */, StateNode const& node, nb::handle /* current */)
{
    auto data = BlobView(node);
    auto take = [&data](void* target, size_t size) {
        if (size > data.size()) { throw std::runtime_error("Checkpoint NumPy RNG state is truncated"); }
        std::memcpy(target, data.data(), size);
        data.remove_prefix(size);
    };
    uint16_t nameLength{};
    take(&nameLength, sizeof(nameLength));
    std::wstring name(nameLength, L'\0');
    take(name.data(), nameLength * sizeof(wchar_t));
    int64_t    position{};
    int64_t    hasGaussian{};
    double     gaussian{};
    auto const keyBytes = data.size() - std::min(data.size(), sizeof(position) + sizeof(hasGaussian) + sizeof(gaussian));
    auto const numpy    = nb::module_::import_("numpy");
    auto       keys     = numpy.attr("frombuffer")(nb::bytes(data.data(), keyBytes), numpy.attr("uint32")).attr("copy")();
    data.remove_prefix(keyBytes);
    take(&position, sizeof(position));
    take(&hasGaussian, sizeof(hasGaussian));
    take(&gaussian, sizeof(gaussian));
    auto label = nb::steal(PyUnicode_FromWideChar(name.data(), static_cast<Py_ssize_t>(name.size())));
    if (!label.is_valid()) { throw nb::python_error(); }
    return nb::make_tuple(label, keys, position, hasGaussian, gaussian);
}

static nb::object CheckpointValue(StateTree const& tree, StateNode const& node, nb::handle current)
{
    if (node.GetType() == StateNode::Type::Scalar) { return ScalarValue(tree, node, current); }
    if (node.GetType() == StateNode::Type::DynamicSizeBlob) { return BytesValue(tree, node, current); }
    return nb::borrow(current);
}

static bool IsEnum(nb::handle const& obj)
{
    static auto Enum = nb::module_::import_("enum").attr("Enum");
    return nb::isinstance(obj, Enum);
}

static bool IsEnumList(nb::list const& obj)
{
    return std::ranges::all_of(obj, [](auto const& item) { return IsEnum(item) && nb::isinstance<int64_t>(item.attr("value")); });
}

static bool IsSimpleNamespace(nb::handle obj)
{
    static auto Namespace = nb::module_::import_("types").attr("SimpleNamespace");
    return nb::isinstance(obj, Namespace);
}

static bool IsArgParseNamespace(nb::handle obj)
{
    static auto Namespace = nb::module_::import_("argparse").attr("Namespace");
    return nb::isinstance(obj, Namespace);
}

static bool IsNamespace(nb::handle obj)
{ return IsSimpleNamespace(obj) || IsArgParseNamespace(obj); }

static bool IsPythonRngState(nb::tuple const& tupleObj)
{
    if (tupleObj.size() != 3) { return false; }
    if (!nb::isinstance<nb::int_>(tupleObj[0])) { return false; }
    if (!nb::isinstance<nb::tuple>(tupleObj[1])) { return false; }
    if (!tupleObj[2].is_none()) { return false; }
    auto stateTuple = nb::cast<nb::tuple>(tupleObj[1]);
    return std::ranges::all_of(stateTuple, [](auto&& i) { return nb::isinstance<nb::int_>(i); });
}

static bool IsNumPyRngState(nb::tuple const& tupleObj)
{
    static constexpr size_t NumpyTupleSize = 5;
    if (tupleObj.size() != NumpyTupleSize) { return false; }
    if (!nb::isinstance<nb::str>(tupleObj[0])) { return false; }
    if (!nb::isinstance<nb::ndarray<uint32_t>>(tupleObj[1])) { return false; }
    if (!nb::isinstance<nb::int_>(tupleObj[2])) { return false; }
    if (!nb::isinstance<nb::int_>(tupleObj[3])) { return false; }
    if (!nb::isinstance<nb::float_>(tupleObj[4])) { return false; }
    return true;
}

static void RegisterStateDictRecrContainerItem(PyStateDictAccessor&           scan,    // NOLINT(readability-function-cognitive-complexity)
                                               StateNode::Handle              node,
                                               bool                           recursive,
                                               std::unordered_set<PyObject*>& visited,
                                               nb::str const&                 key,
                                               nb::handle const&              val,
                                               PySlot                         slot)
{
    // check if nonetype
    if (val.is_none())
    {
        if (scan.Loading()) { scan.RegisterState(node, StrView(key), StateNode::Variant{}, slot, CheckpointValue); }
        return;
    }
    std::string_view keyView = StrView(key);
    if (!nb::isinstance<nb::str>(key) && !nb::isinstance<int64_t>(key))
    {
        throw std::runtime_error(
            fmt::format("[TODO]StateDict::Register] {} key = {} is not string or int\n", scan.GetNodeId(node), keyView));
    }

    if (nb::isinstance<int64_t>(val) || nb::isinstance<double>(val) || nb::isinstance<bool>(val))
    {    //
        scan.RegisterState(node, keyView, ScalarState(val), slot, ScalarValue);
    }
    else if (nb::isinstance<nb::str>(val)) { scan.RegisterState(node, keyView, StringBlob(val), slot, StringValue); }
    else if (nb::isinstance<nb::bytes>(val)) { scan.RegisterState(node, keyView, BytesBlob(val), slot, BytesValue); }
    else if (IsEnum(val))
    {
        if (!nb::isinstance<int64_t>(val.attr("value")))
        {
            throw std::runtime_error("[TODO][StateDict::Register] Only Integer enums supported");
        }
        scan.RegisterState(node, keyView, StateNode::Scalar{nb::cast<int64_t>(val.attr("value"))}, slot, ScalarValue);
    }
    else if (nb::isinstance<nb::tuple>(val))
    {
        auto tupleSize = nb::cast<nb::tuple>(val).size();
        auto tupleObj  = nb::cast<nb::tuple>(val);
        if (tupleSize == 0) { return; }
        if (IsPythonRngState(tupleObj)) { scan.RegisterState(node, keyView, PythonRngStateBlob(tupleObj), slot, PythonRngStateValue); }
        else if (IsNumPyRngState(tupleObj)) { scan.RegisterState(node, keyView, NumPyRngStateBlob(tupleObj), slot, NumPyRngStateValue); }
        else if (IsTuple<nb::str, nb::tuple>(tupleObj))
        {
            scan.RegisterState(node, keyView, StringTupleBlob<nb::tuple>(tupleObj), slot, StringTupleValue<nb::tuple>);
        }
        else if (IsTuple<int64_t, nb::tuple>(tupleObj))
        {
            scan.RegisterState(node, keyView, TrivialTupleBlob<int64_t, nb::tuple>(tupleObj), slot, TrivialTupleValue<int64_t, nb::tuple>);
        }
        else if (IsTuple<double, nb::tuple>(tupleObj))
        {
            scan.RegisterState(node, keyView, TrivialTupleBlob<double, nb::tuple>(tupleObj), slot, TrivialTupleValue<double, nb::tuple>);
        }
        else
        {
            throw std::runtime_error(
                fmt::format("[TODO]StateDict::Register] Unsupported tuple element type for key: {} obj = {}", key, nb::str(tupleObj)));
        }
    }
    else if (nb::isinstance<nb::slice>(val)) { scan.RegisterState(node, keyView, SliceBlob(val), slot, SliceValue); }
    else if (nb::isinstance<nb::list>(val))
    {
        auto listObj = nb::cast<nb::list>(val);
        if (listObj.empty()) { return; }
        // Post-`apply_factories` DTensor lists land here — register each
        // element under its own FQN before the generic per-element-type checks
        // below get a chance to mis-classify them (a list of DTensor
        // instances trips `Unsupported list element type`).
        if (TryRegisterTorchStateDictList(scan, node, key, listObj)) { return; }
        if (IsTuple<nb::str, nb::list>(listObj))
        {
            scan.RegisterState(node, keyView, StringTupleBlob<nb::list>(listObj), slot, StringTupleValue<nb::list>);
        }
        else if (IsTuple<int64_t, nb::list>(listObj))
        {
            scan.RegisterState(node, keyView, TrivialTupleBlob<int64_t, nb::list>(listObj), slot, TrivialTupleValue<int64_t, nb::list>);
        }
        else if (IsTuple<double, nb::list>(listObj))
        {
            scan.RegisterState(node, keyView, TrivialTupleBlob<double, nb::list>(listObj), slot, TrivialTupleValue<double, nb::list>);
        }
        else if (IsEnumList(listObj)) { scan.RegisterState(node, keyView, EnumListBlob(listObj), slot, EnumListValue); }
        else if (IsTuple<nb::dict, nb::list>(listObj))
        {
            if (recursive)
            {
                for (size_t i = 0; i < listObj.size(); ++i)
                {
                    auto                   item      = listObj[i];
                    auto*                  child     = scan.AddDictionaryChild(node, fmt::format("{}.[list]#{}", keyView, i));
                    auto                   childDict = nb::cast<nb::dict>(item);
                    nb::gil_scoped_release release;
                    // TODO_NO_REPARENT : We need to traverse the dictionary even if the node isnt in the snapshotTree
                    RegisterStateDictRecr(
                        scan, child == nullptr ? StateNode::Handle::Invalid : child->handle, childDict, recursive, visited);
                }
            }
        }
        else if (IsTuple<nb::list, nb::list>(listObj))
        {
            if (recursive)
            {
                for (size_t i = 0; i < listObj.size(); ++i)
                {
                    auto item = nb::cast<nb::list>(listObj[i]);
                    for (size_t j = 0; j < item.size(); ++j)
                    {
                        auto const elementKey = fmt::format("{}.[list]#{}.[list]#{}", keyView, i, j);
                        auto const element    = nb::borrow<nb::object>(item[j]);
                        auto const index      = nb::int_(j);
                        RegisterStateDictRecrContainerItem(scan,
                                                           node,
                                                           recursive,
                                                           visited,
                                                           nb::str(elementKey.c_str(), elementKey.size()),
                                                           element,
                                                           PySlot{.container = item, .key = index});
                    }
                }
            }
        }
        else
        {
            throw std::runtime_error(
                fmt::format("[TODO]StateDict::Register] Unsupported list element type for key: {} obj = {}", key, nb::str(listObj)));
        }
    }
    else if (TryRegisterTorchStateDict(scan, node, key, val, slot)) {}
    else if (recursive)
    {
        if (nb::isinstance<nb::dict>(val))
        {
            auto*                  child     = scan.AddDictionaryChild(node, keyView);
            auto                   childDict = nb::cast<nb::dict>(val);
            nb::gil_scoped_release release;
            // TODO_NO_REPARENT : We need to traverse the dictionary even if the node isnt in the snapshotTree
            RegisterStateDictRecr(scan, child == nullptr ? StateNode::Handle::Invalid : child->handle, childDict, recursive, visited);
        }
        // if namespace
        else if (IsNamespace(val))
        {
            auto*                  child     = scan.AddDictionaryChild(node, keyView);
            auto                   childDict = nb::cast<nb::dict>(val.attr("__dict__"));
            nb::gil_scoped_release release;
            // TODO_NO_REPARENT : We need to traverse the dictionary even if the node isnt in the snapshotTree
            RegisterStateDictRecr(scan, child == nullptr ? StateNode::Handle::Invalid : child->handle, childDict, recursive, visited);
        }
    }
    else
    {
        fmt::print(stderr,
                   "[native_ckpt:cli][TODO][StateDict::Register] Skipping unsupported type for key: {} type={}\n",
                   keyView,
                   nb::str(val.type()));
    }
}

void RegisterStateDictRecr(PyStateDictAccessor&           scan,
                           StateNode::Handle              node,
                           nb::dict const&                container,
                           bool                           recursive,
                           std::unordered_set<PyObject*>& visited)
{
    if (visited.contains(container.ptr())) { return; }
    visited.insert(container.ptr());

    std::optional<nb::list> keys;
    size_t                  keyCount = 0;
    {
        nb::gil_scoped_acquire acquire;
        keys.emplace(container.attr("keys")());
        keyCount = keys->size();
    }
    try
    {
        for (size_t index = 0; index < keyCount; ++index)
        {
            nb::gil_scoped_acquire acquire;
            auto                   key   = nb::borrow<nb::object>((*keys)[index]);
            auto                   value = nb::borrow<nb::object>(container[key]);
            try
            {
                RegisterStateDictRecrContainerItem(
                    scan, node, recursive, visited, nb::str(key), value, PySlot{.container = container, .key = key});
            } catch (std::exception const& e)
            {
                fmt::print(stderr,
                           "[native_ckpt:cli][ERROR] Error processing prefix = {}, key: {}: {}\n",
                           scan.GetNodeId(node),
                           nb::str(key),
                           e.what());
                throw;
            }
        }
    } catch (...)
    {
        nb::gil_scoped_acquire acquire;
        keys.reset();
        throw;
    }
    {
        nb::gil_scoped_acquire acquire;
        keys.reset();
    }
}

static void RegisterStateDict(PythonStateTree& self, nb::dict const& stateDict)
{
    auto                   extraDictRef = nb::dict(stateDict);
    nb::gil_scoped_release release;
    self.RegisterStateDict(std::move(extraDictRef));
}

static void SaveAsync(PythonStateTree& self, int iteration, std::filesystem::path const& dirpath)
{
    nb::gil_scoped_release release;
    self.ChainAsyncCall([&self, iteration, dirpath] { self.SaveCheckpoint(static_cast<cipc::SnapshotId>(iteration), dirpath); });
}

namespace
{
struct LoadAccessor : PyStateDictAccessor
{
    LoadAccessor(StateTree& tree, bool restoring) : _tree(tree), _restoring(restoring) {}

    [[nodiscard]] bool         Loading() const override { return true; }
    [[nodiscard]] RankTopology GetRankTopo() const override { return _tree.Topo(); }
    [[nodiscard]] std::string  GetNodeId(StateNode::Handle node) const override
    { return node == StateNode::Handle::Invalid ? std::string{} : _tree.GetNodeId(node); }

    StateNode* AddDictionaryChild(StateNode::Handle parent, std::string_view name) override
    { return RegisterState(parent, name, StateNode::Dict{}); }

    StateNode* RegisterState(StateNode::Handle parent, std::string_view name, StateNode::Variant data) override
    {
        if (parent == StateNode::Handle::Invalid) { return nullptr; }
        auto const path = _tree.GetNodeId(parent);
        return RegisterStateByFQN(path.empty() ? std::string(name) : fmt::format("{}.{}", path, name), std::move(data));
    }

    // The tree splits every address on dots, as the checkpoint reader does.
    StateNode* RegisterStateByFQN(std::string_view fqn, StateNode::Variant data) override
    {
        if (_restoring)
        {
            auto const handle = _tree.FindNodeByFQN(fqn);
            return handle == StateNode::Handle::Invalid ? nullptr : &_tree.GetNode(handle);
        }
        if (!std::holds_alternative<StateNode::Dict>(data) && !std::holds_alternative<DTensor>(data)) { return nullptr; }
        auto [name, parent] = _tree.FindOrAddNodeByFQN(fqn);
        auto& node          = _tree.FindOrAddDictChild(parent, name);
        if (std::holds_alternative<DTensor>(data)) { node.data = std::move(data); }
        return &node;
    }

    void     AcquireTensorObjectRefForSnapshot(StateNode::Handle /* node */, nb::object const& /* obj */) override {}
    void     RetainQuantHeader(std::unique_ptr<checkpoint::quant::Header> /* header */) override {}
    uint64_t RetainBlobData(std::vector<char> /* data */) override { return 0; }

    void Restore(StateNode const& node, PySlot slot, PyDecoder decoder) override
    {
        if (!_restoring) { return; }
        nb::object const current = slot.container[slot.key];
        slot.container[slot.key] = decoder(_tree, node, current);
    }

    private:
    StateTree& _tree;
    bool       _restoring;
};
}    // namespace

static void LoadPythonCheckpoint(PythonStateTree& self, std::filesystem::path const& path, nb::dict const& state, bool allowPartial)
{
    StateTree                     tree(self.SnapshotRegistry().SessionId(), self.SnapshotRegistry().Topo());
    LoadAccessor                  planner(tree, false);
    std::unordered_set<PyObject*> planned;
    RegisterStateDictRecr(planner, StateNode::Handle::Root, state, true, planned);
    auto const                    buffers = checkpoint::distcp::ReadCheckpoint(path, tree, allowPartial);
    LoadAccessor                  restorer(tree, true);
    std::unordered_set<PyObject*> restored;
    RegisterStateDictRecr(restorer, StateNode::Handle::Root, state, true, restored);
}

NB_MODULE(checkpoint, m)    // NOLINT
{
    m.def(
        "wait_for_ckpt_finalize",
        [](uint32_t sessionId, int64_t iteration) {
            nb::gil_scoped_release release;
            WaitForCkptFinalize(sessionId, iteration);
        },
        nb::arg("session_id"),
        nb::arg("iteration"));

    auto cls = nb::class_<PythonStateTree>(std::move(m), "model_state");

    cls.def_static(
           "create_root",
           [](uint32_t                 sessionId,
              uint32_t                 globalRank,
              uint32_t                 globalWorldSize,
              std::vector<std::string> peers,
              uint32_t                 ranksPerPeer,
              uint32_t                 peersPerNode) {
               if (ranksPerPeer == 0)
               {
                   if (peers.empty())
                   {
                       throw std::runtime_error("create_root: ranks_per_peer auto-detect requires a non-empty peers list");
                   }
                   auto numPeers = static_cast<uint32_t>(peers.size());
                   ranksPerPeer  = (globalWorldSize + numPeers - 1) / numPeers;
               }
               else
               {
                   if (peers.empty())
                   {
                       if (ranksPerPeer == globalWorldSize) { peers.emplace_back("localhost"); }
                       else
                       {
                           throw std::runtime_error("create_root: peers list cannot be empty when ranks_per_peer is specified and not "
                                                    "equal to global_world_size");
                       }
                   }
                   else if (peers.size() * ranksPerPeer < globalWorldSize)
                   {
                       throw std::runtime_error(
                           fmt::format("create_root: peers list size {} is too small for global_world_size {} and ranks_per_peer {}",
                                       peers.size(),
                                       globalWorldSize,
                                       ranksPerPeer));
                   }
               }
               return std::make_unique<PythonStateTree>(static_cast<cipc::SessionId>(sessionId),
                                                        RankTopology{
                                                            .rank         = Rank{globalRank},
                                                            .worldSize    = Rank{globalWorldSize},
                                                            .ranksPerPeer = ranksPerPeer,
                                                            .peersPerNode = peersPerNode,
                                                            .peers        = std::move(peers),
                                                        });
           },
           nb::arg("session_id"),
           nb::arg("global_rank"),
           nb::arg("global_world_size"),
           nb::arg("peers"),
           nb::arg("ranks_per_peer") = 0,
           nb::arg("peers_per_node") = 1)
        .def_prop_ro("session_id", [](PythonStateTree const& self) { return static_cast<uint32_t>(self.SnapshotRegistry().SessionId()); })
        .def_prop_ro("globalRank", [](PythonStateTree const& self) { return static_cast<uint32_t>(self.SnapshotRegistry().GlobalRank()); })
        .def_prop_ro("globalWorldSize",
                     [](PythonStateTree const& self) { return static_cast<uint32_t>(self.SnapshotRegistry().GlobalWorldSize()); })
        .def_prop_rw(
            "startedAt",
            [](PythonStateTree const& self) { return self.SnapshotRegistry().startedAt.count(); },
            [](PythonStateTree& self, int64_t startedAt) { self.SetStartedAt(startedAt); })
        .def("register_state_dict", &RegisterStateDict, nb::arg("state_dict"))
        .def("finalize_registry",
             [](PythonStateTree& self) {
                 nb::gil_scoped_release release;
                 self.FinalizeRegistry();
             })
        .def_prop_ro("snapshot_size",
                     [](PythonStateTree& self) {
                         nb::gil_scoped_release release;
                         self.WaitForAsyncCalls();
                         return self.SnapshotRegistry().GetTotalSnapshotStateSizeInBytes();
                     })
        .def("save_async", &SaveAsync, nb::arg("iteration"), nb::arg("dirpath"))
        .def(
            "save",
            [](PythonStateTree& self, int iteration, std::filesystem::path const& dirpath) {
                SaveAsync(self, iteration, dirpath);
                nb::gil_scoped_release release;
                self.WaitForAsyncCalls();
            },
            nb::arg("iteration"),
            nb::arg("dirpath"))
        .def("wait_for_async_completion",
             [](PythonStateTree& self) {
                 nb::gil_scoped_release release;
                 self.WaitForAsyncCalls();
             })
        .def(
            "load_checkpoint",
            [](PythonStateTree& self, std::filesystem::path const& path, nb::dict const& state, bool allowPartial) {
                nb::gil_scoped_release release;
                LoadPythonCheckpoint(self, path, state, allowPartial);
            },
            nb::arg("path"),
            nb::arg("state_dict"),
            nb::arg("allow_partial_load"));
    ;
}
